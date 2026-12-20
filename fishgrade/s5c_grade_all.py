#!/usr/bin/env python3
"""Step 4+5c+5e on every frame, restricted to the pixels the output can ever use.

region_i = bbox( crop windows of frames i-1, i, i+1 ) + 64 px  (what RIFE / the crop will read)
graded   = look.apply( base_correct(frame_i) , alpha_i )       base_correct = dehaze -> clarity -> S-curve
Saved as work/graded/{i}.npz  (uint16 RGB region, uint8 alpha region, roi). Then flicker smoothing:
the high-frequency wobble of mean luma / hue of background and fish (measured inside each frame's crop window)
is removed; slow, content-driven changes are left alone.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.signal import savgol_filter

from fishgrade import grade, look
from fishgrade.common import *  # noqa

GRADED = WORK / "graded"
PAD = 64
_G = {}


def windows():
    cp = np.load(WORK / "crop_path.npz")
    cx, cy, w, h = cp["cx"], cp["cy"], cp["w"], cp["h"]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def region_of(i, win):
    ks = [k for k in (i - 1, i, i + 1) if 0 <= k < N]
    x0, y0 = win[ks, 0].min() - PAD, win[ks, 1].min() - PAD
    x1, y1 = win[ks, 2].max() + PAD, win[ks, 3].max() + PAD
    return (max(0, int(np.floor(x0))), max(0, int(np.floor(y0))), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1))))


def _init():
    cv2.setNumThreads(1)
    _G["look"] = look.Look.load(WORK / "look.npz")
    c = np.load(WORK / "dehaze_ctx.npz")
    _G["A"], _G["T"] = c["A"], c["T"]


def _grade(job):
    i, roi = job
    x0, y0, x1, y1 = roi
    img = load_frame_f32(i, roi)
    a8 = cv2.imread(str(MASK_DIR / "alpha" / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
    alpha = a8.astype(np.float32) / 255.0
    base = grade.base_correct(img, _G["A"][i], _G["T"][i], roi)
    out = _G["look"].apply(base, alpha, roi)
    np.savez(GRADED / f"{i:04d}.npz", rgb=np.rint(out * 65535).astype(np.uint16), alpha=a8, roi=np.array(roi))
    return i


def load_graded(i):
    d = np.load(GRADED / f"{i:04d}.npz")
    return d["rgb"], d["alpha"], tuple(int(v) for v in d["roi"])


def lab_stats(rgb_u16, a8, rect, roi):
    """mean L*, a*, b* of background (alpha~0) and fish core inside the window `rect` (full-frame coords)."""
    x0, y0, x1, y1 = [int(round(v)) for v in rect]
    rx0, ry0 = roi[0], roi[1]
    sub = rgb_u16[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
    al = a8[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
    sub = cv2.resize(sub, (sub.shape[1] // 4, sub.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535.0
    al = cv2.resize(al, (al.shape[1] // 4, al.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lab = cv2.cvtColor(sub, cv2.COLOR_RGB2LAB)
    bg, fi = al < 0.01, al > 0.97
    s = lambda m: lab[m].mean(0) if m.sum() > 20 else np.full(3, np.nan, np.float32)
    return s(bg), s(fi)


def flicker_pass(win):
    stats_bg, stats_fi = [], []
    for i in range(N):
        rgb, a8, roi = load_graded(i)
        b, f = lab_stats(rgb, a8, win[i], roi)
        stats_bg.append(b); stats_fi.append(f)
    sb, sf = np.array(stats_bg, float), np.array(stats_fi, float)
    res = {}
    for name, S in (("bg", sb), ("fish", sf)):
        ok = ~np.isnan(S).any(1)
        S2 = S.copy()
        for c in range(3):
            S2[~ok, c] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), S[ok, c])
        trend = np.stack([savgol_filter(S2[:, c], 9, 2) for c in range(3)], 1)
        d = trend - S2                                                    # correction = trend - raw (high-frequency part)
        lim = np.array([0.08 * np.maximum(S2[:, 0], 1.0), np.full(N, 1.2), np.full(N, 1.2)]).T     # L: +-8 % relative, a/b: +-1.2
        d[:, 0] = np.clip(d[:, 0], -lim[:, 0], lim[:, 0])
        d[:, 1:] = np.clip(d[:, 1:], -1.2, 1.2)
        res[name] = (S2, d)
    hf = lambda S: np.std(S - np.stack([savgol_filter(S[:, c], 9, 2) for c in range(3)], 1), axis=0)
    before = {k: hf(v[0]).round(3).tolist() for k, v in res.items()}
    # apply: bg weight (1-alpha), fish weight alpha, on the stored regions
    for i in range(N):
        rgb, a8, roi = load_graded(i)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 65535.0, cv2.COLOR_RGB2LAB)
        a = a8.astype(np.float32)[..., None] / 255.0
        dL = res["bg"][1][i] * (1 - a) + res["fish"][1][i] * a
        lab[..., 0] += dL[..., 0]
        lab[..., 1] += dL[..., 1]
        lab[..., 2] += dL[..., 2]
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        np.savez(GRADED / f"{i:04d}.npz", rgb=np.rint(out * 65535).astype(np.uint16), alpha=a8, roi=np.array(roi))
    # after (re-measure)
    sb2, sf2 = [], []
    for i in range(N):
        rgb, a8, roi = load_graded(i)
        b, f = lab_stats(rgb, a8, win[i], roi)
        sb2.append(b); sf2.append(f)
    after = {}
    for name, S in (("bg", np.array(sb2, float)), ("fish", np.array(sf2, float))):
        ok = ~np.isnan(S).any(1)
        S2 = S.copy()
        for c in range(3):
            S2[~ok, c] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), S[ok, c])
        after[name] = hf(S2).round(3).tolist()
    print(f"[flicker] high-frequency wobble std (L*, a*, b*) before -> after: bg {before['bg']} -> {after['bg']}; fish {before['fish']} -> {after['fish']}")
    return before, after


def main():
    GRADED.mkdir(exist_ok=True)
    win = windows()
    jobs = [(i, region_of(i, win)) for i in range(N)]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        done = list(ex.map(_grade, [j for j in jobs], chunksize=1))
    sz = [(r[2] - r[0], r[3] - r[1]) for _, r in jobs]
    print(f"[grade] {len(done)} frames graded; region sizes {min(s[0] for s in sz)}x{min(s[1] for s in sz)} .. {max(s[0] for s in sz)}x{max(s[1] for s in sz)}")
    flicker_pass(win)


if __name__ == "__main__":
    main()
