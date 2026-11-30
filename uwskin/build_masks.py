#!/usr/bin/env python3
"""Stage C: blended SAM masks -> stabilised skin alpha.

1. every part mask (person, hair, snorkel, flipper, watch, shorts) is smoothed
   along time by warping its +-2 neighbours onto the current frame with DIS
   optical flow (forward-backward consistency gated), so edges do not jitter
   but also never lag (motion compensated);
2. skin_raw = person - parts - dark gear  (uwskin.skin), per frame;
3. skin_raw is flow-smoothed again over +-3 frames;
4. the soft skin mask is snapped to image edges with a guided filter inside a
   narrow band around the mask boundary and feathered ~1px, never growing
   outward more than 1 px (no halo of un-graded water around the body).

Writes  masks/{person,skin_raw,skin_alpha}/<frame>.png  and  mask_metrics.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.skin import skin_from_parts, ell, LUMA
from matte import guided_filter

cv2.setNumThreads(2)
PARTS = ["person", "hair", "snorkel", "flipper", "watch", "shorts", "lens"]
RAW = WORK / "raw"
OUT = WORK / "masks"
FLOW_SCALE = 0.5
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


class Flow:
    """Lazy cache of gray frames and pairwise DIS flows at half resolution."""

    def __init__(self):
        self.gray, self.cache = {}, {}

    def g(self, i):
        if i not in self.gray:
            im = cv2.imread(str(frame_path(i)), cv2.IMREAD_GRAYSCALE)
            self.gray[i] = cv2.resize(im, None, fx=FLOW_SCALE, fy=FLOW_SCALE, interpolation=cv2.INTER_AREA)
        return self.gray[i]

    def f(self, a, b):                      # flow a->b: a(x) ~ b(x+f)
        if (a, b) not in self.cache:
            self.cache[(a, b)] = DIS.calc(self.g(a), self.g(b), None)
        return self.cache[(a, b)]

    def drop_before(self, i):
        for k in [k for k in self.gray if k < i - 8]:
            del self.gray[k]
        for k in [k for k in self.cache if min(k) < i - 8]:
            del self.cache[k]


def warp_from(F: Flow, t, s, M, H, W):
    """Bring mask M (frame s) onto frame t. Returns (warped, consistency 0/1)."""
    f_ts, f_st = F.f(t, s), F.f(s, t)
    h, w = f_ts.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xs, ys = xx + f_ts[..., 0], yy + f_ts[..., 1]
    back = cv2.remap(f_st, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err = np.hypot(f_ts[..., 0] + back[..., 0], f_ts[..., 1] + back[..., 1]) / FLOW_SCALE   # px at full res
    ok = (err < 1.5).astype(np.float32)
    ok = cv2.erode(ok, np.ones((3, 3), np.uint8))
    inb = ((xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)).astype(np.float32)
    mx = cv2.resize(xs / FLOW_SCALE, (W, H), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(ys / FLOW_SCALE, (W, H), interpolation=cv2.INTER_LINEAR)
    Mw = cv2.remap(M, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    c = cv2.resize(ok * inb, (W, H), interpolation=cv2.INTER_LINEAR)
    return Mw, c


def smooth_time(F, get, t, lo, hi, weights, H, W):
    acc = get(t).astype(np.float32).copy()
    wsum = np.ones((H, W), np.float32)
    for k, wk in enumerate(weights, start=1):
        for s in (t - k, t + k):
            if s < lo or s > hi:
                continue
            Mw, c = warp_from(F, t, s, get(s).astype(np.float32), H, W)
            acc += wk * c * Mw
            wsum += wk * c
    return acc / wsum


def refine_alpha(soft, rgb, s_px):
    """Edge-snapped, feathered alpha. soft: temporally smoothed 0..1."""
    m = soft >= 0.5
    if m.sum() == 0:
        return np.zeros_like(soft)
    m8 = m.astype(np.uint8)
    r_in = max(1, int(round(0.006 * s_px)))
    inner = cv2.erode(m8, ell(r_in)).astype(np.float32)
    outer = cv2.dilate(m8, ell(1)).astype(np.float32)
    I = cv2.GaussianBlur((rgb @ LUMA).astype(np.float32), (0, 0), 0.6)
    r = max(2, int(round(0.008 * s_px)))
    g = np.clip(guided_filter(I, soft.astype(np.float32), r, 1e-3), 0, 1)
    a = np.minimum(np.maximum(g, inner), outer)
    sig = float(np.clip(0.0025 * s_px, 0.7, 1.6))
    a = np.minimum(cv2.GaussianBlur(a, (0, 0), sig), outer)
    # outer edge: never lets un-graded water in -> pull the outer rim in by ~1 px
    a = np.minimum(a, cv2.GaussianBlur(cv2.erode(m8, ell(1)).astype(np.float32), (0, 0), sig) * 1.0 + inner * 0)
    return np.clip(a, 0, 1).astype(np.float32)


def main():
    kfs = json.loads((WORK / "keyframes.json").read_text())
    lo, hi = kfs[0], kfs[-1]
    if len(sys.argv) > 1:                    # test window  a:b  (inclusive)
        lo, hi = map(int, sys.argv[1].split(":"))
    for d in ("person", "skin_raw", "skin_alpha"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    img0 = cv2.imread(str(frame_path(lo)))
    H, W = img0.shape[:2]
    F = Flow()
    cache: dict[tuple[str, int], np.ndarray] = {}

    def load(part, i):
        key = (part, i)
        if key not in cache:
            p = RAW / part / f"{i:05d}.png"
            m = cv2.imread(str(p), 0)
            cache[key] = (m.astype(np.float32) / 255) if m is not None else np.zeros((H, W), np.float32)
        return cache[key]

    # ---- pass 1: parts smoothed in time -> skin_raw -------------------------
    t0 = time.time()
    metrics = {"frames": {}}
    for t in range(lo, hi + 1):
        rgb = cv2.cvtColor(cv2.imread(str(frame_path(t))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        parts = {p: smooth_time(F, lambda i, p=p: load(p, i), t, lo, hi, [0.6, 0.25], H, W) for p in PARTS}
        skin, dbg = skin_from_parts(rgb, parts)
        cv2.imwrite(str(OUT / "person" / f"{t:05d}.png"), (parts["person"] * 255).astype(np.uint8))
        cv2.imwrite(str(OUT / "skin_raw" / f"{t:05d}.png"), skin.astype(np.uint8) * 255)
        metrics["frames"][t] = {"person_area": int((parts["person"] >= 0.5).sum()), "skin_area": int(skin.sum()),
                                "dark_frac": round(float(dbg.get("dark_frac", 0.0)), 3)}
        for k in [k for k in cache if k[1] < t - 4]:
            del cache[k]
        F.drop_before(t)
        if (t - lo) % 12 == 0:
            print(f"[masks] pass1 frame {t}  person {metrics['frames'][t]['person_area']}  skin {metrics['frames'][t]['skin_area']}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- pass 2: skin smoothed in time, edge-snapped ------------------------
    F = Flow()
    cache.clear()

    def load_skin(i):
        key = ("skin_raw", i)
        if key not in cache:
            cache[key] = cv2.imread(str(OUT / "skin_raw" / f"{i:05d}.png"), 0).astype(np.float32) / 255
        return cache[key]

    prev = None
    jit_raw, jit_fin = [], []
    for t in range(lo, hi + 1):
        rgb = cv2.cvtColor(cv2.imread(str(frame_path(t))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        soft = smooth_time(F, load_skin, t, lo, hi, [0.7, 0.4, 0.15], H, W)
        s_px = float(np.sqrt(max(1, metrics["frames"][t]["person_area"])))
        a = refine_alpha(soft, rgb, s_px)
        cv2.imwrite(str(OUT / "skin_alpha" / f"{t:05d}.png"), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
        if prev is not None and a.sum() > 50:
            tp = t - 1
            Mw, c = warp_from(F, t, tp, prev[1], H, W)             # previous final alpha moved onto t
            Rw, _ = warp_from(F, t, tp, load_skin(tp), H, W)
            denom = max(1.0, float(a.sum()))
            jit_fin.append(float((np.abs(a - Mw) * c).sum() / denom))
            jit_raw.append(float((np.abs(load_skin(t) - Rw) * c).sum() / denom))
        prev = (t, a)
        metrics["frames"][t]["alpha_area"] = float(a.sum())
        for k in [k for k in cache if k[1] < t - 5]:
            del cache[k]
        F.drop_before(t)
    metrics["jitter_raw_mean"] = float(np.mean(jit_raw)) if jit_raw else None
    metrics["jitter_final_mean"] = float(np.mean(jit_fin)) if jit_fin else None
    metrics["jitter_raw_p95"] = float(np.percentile(jit_raw, 95)) if jit_raw else None
    metrics["jitter_final_p95"] = float(np.percentile(jit_fin, 95)) if jit_fin else None
    (WORK / "mask_metrics.json").write_text(json.dumps(metrics, indent=1))
    print("[masks] jitter (area change unexplained by motion, fraction of mask area): "
          f"raw {metrics['jitter_raw_mean']:.4f} (p95 {metrics['jitter_raw_p95']:.4f}) -> "
          f"final {metrics['jitter_final_mean']:.4f} (p95 {metrics['jitter_final_p95']:.4f})", flush=True)
    print("[masks] DONE", flush=True)


if __name__ == "__main__":
    main()
