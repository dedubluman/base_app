#!/usr/bin/env python3
"""Render the graded 1920x1080 H.264 MP4.

Per frame:  water pass (global grade + exposure normalisation + vignette)
            -> masked skin pass (composite with the stabilised skin alpha)
            -> adaptive clarity (band-pass auto gain, boost only, half on skin)
            -> scale to 1080 high, pillarbox to 1920x1080, ffmpeg libx264.

All frame-to-frame statistics (exposure, skin white balance, clarity gains)
are computed first and smoothed along time, so nothing pumps or flickers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.grade import GlobalGrade, protect_highlights
from uwskin import skin_grade as SG
from uwskin.skin import LUMA

N = 294
MASK_DIR = WORK / "masks"
SIGS = [1.2, 3.0, 8.0, 20.0]                       # band edges (DoG)
TARGET = np.array([0.0082, 0.0109, 0.0108], np.float32)   # mean band-pass std of the 3 reference stills
CAP = np.array([1.25, 1.9, 2.2], np.float32)               # boost-only caps; fine band small (grain stays natural)
SKIN_CLARITY = 0.5
# first close-up frames: the dive-mask lens is lit by reflections and neither the luminance rule nor SAM finds it, so the
# skin pass fades in (a near-black face there; the lack of warmth is invisible, a brown lens would not be)
SKIN_STRENGTH = {148: 0.0, 149: 0.5}
SOFT_T = 0.04                                              # soft limiter on band amplitude (no halos at strong edges)


def read_rgb(i):
    return cv2.cvtColor(cv2.imread(str(frame_path(i))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def read_mask(sub, i, shape):
    p = MASK_DIR / sub / f"{i:05d}.png"
    m = cv2.imread(str(p), 0) if p.exists() else None
    return np.zeros(shape, np.float32) if m is None else m.astype(np.float32) / 255


def smooth(x, sigma, mask=None):
    """Gaussian smoothing in time; gaps (mask False) are filled linearly first."""
    x = np.asarray(x, np.float64)
    if mask is not None and not mask.all():
        idx = np.arange(len(x))
        if mask.sum() == 0:
            return x
        x = np.interp(idx, idx[mask], x[mask])
    return gaussian_filter1d(x, sigma, mode="nearest")


def bands(lum):
    g = [cv2.GaussianBlur(lum, (0, 0), s) for s in SIGS]
    return [g[k] - g[k + 1] for k in range(3)]


def band_stds(lum, valid):
    mid = valid & (lum > 0.12) & (lum < 0.8)
    if mid.sum() < 2000:
        return None
    return np.array([float(b[mid].std()) for b in bands(lum)], np.float32)


def clarity(img, alpha, gains):
    """Boost band-pass detail of the luma by per-band gains (>=1), soft-limited."""
    y = img @ LUMA
    bp = bands(y)
    gm = (1.0 - alpha) + SKIN_CLARITY * alpha                                   # per-pixel strength (skin: half)
    midw = np.clip(4.0 * y * (1 - y) * 1.3, 0.0, 1.0)                           # keep deep shadows / highlights calm
    d = np.zeros_like(y)
    for g, b in zip(gains, bp):
        d += (g - 1.0) * SOFT_T * np.tanh(b / SOFT_T)
    d *= gm * midw
    ratio = np.clip((y + d) / np.maximum(y, 0.02), 0.5, 2.0)
    return np.clip(img * ratio[..., None], 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "diver_graded_1080p.mp4")
    ap.add_argument("--frames", default=f"0:{N}", help="a:b (b exclusive) for tests")
    ap.add_argument("--model", type=Path, default=WORK / "global_grade4.json")
    ap.add_argument("--stills", type=Path, default=None, help="write 1:1 PNG stills of these frames (comma list) instead of video")
    ap.add_argument("--no-skin", action="store_true")
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--stats", default=None, help="a:b frame window for the statistics passes (tests only)")
    a = ap.parse_args()
    f0, f1 = map(int, a.frames.split(":"))
    gg = GlobalGrade(a.model)
    d = json.loads(a.model.read_text())
    H, W = 1078, 1232
    t0 = time.time()

    # ---------- pass A: per-frame statistics ---------------------------------
    s0, s1 = (0, N) if a.stats is None else map(int, a.stats.split(":"))
    m_exp = np.zeros(N); lit_ok = np.zeros(N, bool)
    y_lit = np.ones(N); wb = np.ones((N, 3)); sk_area = np.zeros(N)
    for i in range(s0, s1):
        x = read_rgb(i)
        person = read_mask("person", i, (H, W)) >= 0.5
        excl = cv2.dilate(person.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
        m_exp[i] = float((x @ LUMA)[~excl].mean())
        al = read_mask("skin_alpha", i, (H, W))
        sk = al >= 0.5
        sk_area[i] = sk.sum()
        if not a.no_skin and sk.sum() > 400:
            st = SG.frame_stats(x, sk)
            if st is not None:
                g = SG.wb_gains(st["med_lin"], st["L_src"])
                wb[i], y_lit[i], lit_ok[i] = g, st["y_lit"], True
        if i % 49 == 0:
            print(f"[A] frame {i} m {m_exp[i]:.3f} skin px {int(sk_area[i])} lit_ok {bool(lit_ok[i])}  ({time.time()-t0:.0f}s)", flush=True)
    if a.stats is not None:                  # outside the test window reuse the nearest measured frame
        m_exp[:s0] = m_exp[s0]; m_exp[s1:] = m_exp[s1 - 1]
        lit_ok[:s0] = False; lit_ok[s1:] = False
    m_s = smooth(m_exp, 4.0)
    gain_t = np.clip(np.exp(-d["gamma"] * (np.log(m_s) - np.log(d["mref"]))), *d["gclamp"])
    ylit_s = np.exp(smooth(np.log(y_lit), 3.0, lit_ok))
    wb_s = np.exp(np.stack([smooth(np.log(wb[:, c]), 3.0, lit_ok) for c in range(3)], 1))
    # a frame is "skin active" when its alpha has area; fade stats-driven skin in/out with the alpha itself

    # clarity statistics need the graded luma -> water pass once per frame
    bstd = np.full((N, 3), np.nan, np.float32)
    for i in range(s0, s1):
        x = read_rgb(i)
        w = protect_highlights(gg(np.clip(x * gain_t[i], 0, None)), x)
        person = read_mask("person", i, (H, W)) >= 0.5
        valid = ~(cv2.dilate(person.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
        s = band_stds(w @ LUMA, valid)
        if s is not None:
            bstd[i] = s
        if i % 49 == 0:
            print(f"[A2] frame {i} band std {np.round(bstd[i], 4)} ({time.time()-t0:.0f}s)", flush=True)
    ok = ~np.isnan(bstd[:, 0])
    cg = np.ones((N, 3), np.float32)
    for k in range(3):
        raw = np.where(ok, np.clip(TARGET[k] / np.maximum(np.nan_to_num(bstd[:, k], nan=1.0), 1e-5), 1.0, CAP[k]), 1.0)
        cg[:, k] = smooth(raw, 5.0, ok)
    stats = {"m_exp": m_exp.tolist(), "gain": gain_t.tolist(), "wb": wb_s.tolist(), "y_lit": ylit_s.tolist(), "clarity_gain": cg.tolist()}
    (WORK / "render_stats.json").write_text(json.dumps(stats))
    print(f"[A] stats done in {time.time()-t0:.0f}s; exposure gain {gain_t.min():.2f}-{gain_t.max():.2f}; clarity gains max {cg.max(0).round(2)}", flush=True)

    # ---------- pass B: render -------------------------------------------------
    still_ids = None if a.stills is None else {int(v) for v in str(a.stills).split(",")}
    proc = None
    if still_ids is None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-framerate", "30000/1001", "-i", "-",
               "-i", str(VIDEO), "-map", "0:v:0", "-map", "1:a:0?",
               "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
               "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-profile:v", "high",
               "-x264-params", "aq-mode=3:deblock=-1,-1", "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
               "-c:a", "aac", "-b:a", "128k", str(a.out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rng = np.random.default_rng(7)
    new_w = int(round(W * 1080 / H / 2)) * 2                  # 1234
    pad = (1920 - new_w) // 2
    for i in range(f0, f1):
        if still_ids is not None and i not in still_ids:
            continue
        x = read_rgb(i)
        water = protect_highlights(gg(np.clip(x * gain_t[i], 0, None)), x)
        al = read_mask("skin_alpha", i, (H, W)) * SKIN_STRENGTH.get(i, 1.0)
        if not a.no_skin and al.max() > 1e-3:
            sk = SG.apply(x, al, water, wb_s[i].astype(np.float32), float(ylit_s[i]))
            comp = water * (1 - al[..., None]) + sk * al[..., None]
        else:
            comp = water
        comp = clarity(comp, al, cg[i])
        if still_ids is not None:
            out = (np.clip(comp, 0, 1) * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(str(WORK / "stills" / f"graded_{i:05d}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            continue
        # 8-bit with triangular dither (kills banding in the deep-navy gradients, invisible as noise)
        dith = (rng.random((H, W, 1), dtype=np.float32) + rng.random((H, W, 1), dtype=np.float32) - 1.0)
        out8 = np.clip(comp * 255 + dith, 0, 255).astype(np.uint8) if False else np.clip(np.round(comp * 255 + dith * 0.5), 0, 255).astype(np.uint8)
        sc = cv2.resize(out8, (new_w, 1080), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((1080, 1920, 3), np.uint8)
        canvas[:, pad:pad + new_w] = sc
        proc.stdin.write(canvas.tobytes())
        if i % 30 == 0:
            print(f"[B] frame {i}/{f1}  ({time.time()-t0:.0f}s)", flush=True)
    if proc is not None:
        proc.stdin.close()
        rc = proc.wait()
        print(f"[B] ffmpeg exit {rc}; wrote {a.out}", flush=True)


if __name__ == "__main__":
    (WORK / "stills").mkdir(exist_ok=True)
    main()
