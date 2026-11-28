#!/usr/bin/env python3
"""Per-frame alpha matte for the moray eel from the raw SAM 3.1 masks (no hull, no closing).

  trimap   foreground = mask eroded 6 px, background = complement of mask dilated 6 px, unknown = band between
  matting  closed-form (pymatting.estimate_alpha_cf) on a crop around the eel; guided filter (r=4, eps=1e-4) fallback
  check    mean |d alpha| in the edge band between consecutive frames; frames > 2x the median are listed
Output: .cache/eel/alpha/<frame:05d>.png (uint8, full frame) and .cache/eel/alpha_stats.json

    .cache/eel/venv/bin/python eel_matte.py [--frames 0 362] [--only 12 57 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)   # no OpenCV thread pool in the parent: a fork after it can deadlock the workers

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import eel_grade as g  # noqa: E402

WORK = g.WORK
RAWD = WORK / "masks_raw"
PICK = WORK / "masks_pick"   # raw SAM masks reduced to the eel component, no closing / hull
ALPHA = WORK / "alpha"
GAIN = 1.8                  # contrast on the solved alpha -> ~2-3 px soft edge (closed-form band alone is ~6 px)
GF_R = 3                    # edge-preserving polish of the solved alpha (guided filter, eps 1e-4); 0 = off
R = 6                      # trimap band half-width, px
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))


def pick_component(m, prev):
    """Keep the connected component that overlaps the previous frame's mask (largest if none does)."""
    cnt, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if cnt <= 2:
        return m
    if prev is not None and prev.any():
        ov = np.bincount(lbl[prev > 0], minlength=cnt)
        ov[0] = 0
        if ov.max() > 0:
            return (lbl == int(ov.argmax())).astype(np.uint8)
    return (lbl == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)


def matte_frame(i):
    from pymatting import estimate_alpha_cf
    m = (cv2.imread(str(PICK / f"{i:05d}.png"), 0) > 127).astype(np.uint8)
    out = np.zeros((g.H, g.W), np.uint8)
    if not m.any():
        return out
    src = g.load_src(i)
    ys, xs = np.where(m)
    M = 40
    y0, y1 = max(0, ys.min() - M), min(g.H, ys.max() + M)
    x0, x1 = max(0, xs.min() - M), min(g.W, xs.max() + M)
    mc = m[y0:y1, x0:x1]
    img = src[y0:y1, x0:x1]
    fg, bg = cv2.erode(mc, K), 1 - cv2.dilate(mc, K)
    tri = np.full(mc.shape, 0.5)
    tri[fg > 0], tri[bg > 0] = 1.0, 0.0
    try:
        a = estimate_alpha_cf(img.astype(np.float64), tri)
    except Exception as e:  # fallback requested by the brief
        print(f"frame {i}: closed-form failed ({e}); guided filter r=4 eps=1e-4", flush=True)
        a = cv2.ximgproc.guidedFilter(np.ascontiguousarray(g.luma(img)), tri.astype(np.float32), 4, 1e-4)
        a = np.where(fg > 0, 1.0, np.where(bg > 0, 0.0, a))
    a = np.clip(a, 0, 1).astype(np.float32)
    if GF_R:   # removes the stair-steps of the solved alpha; changes alpha only at the contour
        a = np.clip(cv2.ximgproc.guidedFilter(np.ascontiguousarray(g.luma(img)), a, GF_R, 1e-4), 0, 1)
    a = np.clip((a - 0.5) * GAIN + 0.5, 0, 1)
    out[y0:y1, x0:x1] = np.rint(a * 255).astype(np.uint8)
    return out


def _job(i):
    return i, matte_frame(i)


def _init(pick, gain, gf):
    global PICK, GAIN, GF_R
    PICK, GAIN, GF_R = Path(pick), gain, gf
    cv2.setNumThreads(1)


def read_alpha(i):
    return cv2.imread(str(ALPHA / f"{i:05d}.png"), 0).astype(np.float32) / 255


def edge_stats(n):
    """Mean |alpha_t - alpha_(t-1)| over the edge band (alpha 0.05-0.95 in either frame)."""
    d = np.zeros(n)
    prev = read_alpha(0)
    for t in range(1, n):
        cur = read_alpha(t)
        band = ((prev > 0.05) & (prev < 0.95)) | ((cur > 0.05) & (cur < 0.95))
        d[t] = float(np.abs(cur - prev)[band].mean()) if band.any() else 0.0
        prev = cur
    return d


def main():
    global RAWD, ALPHA, PICK, GAIN, GF_R
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=None, help="re-matte just these frames")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--raw", default="masks_raw", help="raw SAM mask folder inside the workspace")
    ap.add_argument("--alpha", default="alpha", help="output alpha folder inside the workspace")
    ap.add_argument("--stats", default="alpha_stats.json")
    ap.add_argument("--gain", type=float, default=GAIN)
    ap.add_argument("--gf", type=int, default=GF_R)
    a = ap.parse_args()
    RAWD, ALPHA, GAIN, GF_R = WORK / a.raw, WORK / a.alpha, a.gain, a.gf
    PICK = WORK / f"pick_{a.alpha}"
    ALPHA.mkdir(exist_ok=True)
    n = len(list(RAWD.glob("*.png")))
    # sequential pass: component selection needs the previous frame
    PICK.mkdir(exist_ok=True)
    prev = None
    for t in range(n):
        m = (cv2.imread(str(RAWD / f"{t:05d}.png"), 0) > 127).astype(np.uint8)
        if m.any():
            m = pick_component(m, prev)
        cv2.imwrite(str(PICK / f"{t:05d}.png"), m * 255)
        prev = m
    todo = a.only if a.only else list(range(n))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(str(PICK), GAIN, GF_R)) as pool:
        for k, (i, al) in enumerate(pool.imap_unordered(_job, todo, chunksize=2)):
            cv2.imwrite(str(ALPHA / f"{i:05d}.png"), al)
            if k % 60 == 0:
                print(f"matte {k + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    d = edge_stats(n)
    med = float(np.median(d[1:]))
    flagged = [int(t) for t in range(1, n) if d[t] > 2 * med]
    (WORK / a.stats).write_text(json.dumps({"edge_change": d.tolist(), "median": med, "flagged": flagged}))
    print(f"edge-band alpha change: median {med:.4f}, max {d.max():.4f} at {int(d.argmax())}; "
          f">2x median: {len(flagged)} frames {flagged[:40]}")


if __name__ == "__main__":
    main()
