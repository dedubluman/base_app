"""Acceptance on finished 1080x1920 frames (graded crops, or frames decoded from the mp4) at the reference photos' own pixel size.
   python -m pipeline.check916 --anchors [--dir crop]     background dE00, top band and class medians on A, B, C
   python -m pipeline.check916 --drift [--of n]           class medians, sand L* over every used frame"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, bglook as BG
from .diver import TGT, small, CLS
OW, OH = 1080, 1920; K = PL.FW / BG.W; TOP = {1: (42, -8, -33), 2: (50, -17, -27), 3: (49, -17, -25)}; lab = BG.lab
cam = lambda i: np.array(json.loads((WORK / "cam.json").read_text())[str(i)])


def on_ref_grid(img, M):
    """output frame resampled on the reference photo's pixel grid, and where that grid lies inside the crop"""
    s = K / float(np.hypot(M[0, 0], M[1, 0])); b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), .42 * np.sqrt(max(s * s - 1, .01))); inv = np.linalg.inv(np.vstack([M, [0, 0, 1]])); X, Y = np.meshgrid((np.arange(BG.W) + .5) * K - .5, (np.arange(BG.H) + .5) * K - .5)
    u, v = inv[0, 0] * X + inv[0, 1] * Y + inv[0, 2], inv[1, 0] * X + inv[1, 1] * Y + inv[1, 2]; o = cv2.remap(b, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); m = 1.2 * s; return np.clip(o, 0, 1), (u > m) & (u < OW - m) & (v > m) & (v < OH - m)


def classes(i, r): c = cv2.imread(str(WORK / "cls" / f"{i:04d}.png")).astype(np.float32) / 255; al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; return al, c[..., 2], c[..., 1]


def anchor(img, k, verbose=True):
    i = ANCHORS[k]; r = PL.roi(i); x, y = BG.register(k); out, ins = on_ref_grid(img, cam(i)); a, g, h = classes(i, r); al, ge, sh = small(a, r), small(g * (a > .5), r), small(h * (a > .5), r); lo, lr = lab(out), lab(y); R = {}; med = lambda a, m: np.median(a[m], 0).round(1)
    bg = ins & (cv2.dilate((al > .05).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0); de = deltaE2000(out, y); R["bg dE00"] = (round(float(de[bg].mean()), 2), "p95 %.2f, limit 2.5" % np.percentile(de[bg], 95)); ys = np.nonzero(ins)[0]; top = bg & (np.arange(BG.H)[:, None] < ys.min() + .05 * (ys.max() - ys.min())); m = med(lo, top); R["top 5 %"] = (m.tolist(), "photo", med(lr, top).tolist(), "brief", TOP[k], "max diff %.1f (limit 3)" % np.abs(m - TOP[k]).max())
    q = cv2.erode((al > .98).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; M = {"skin": q & (al - ge - sh > .96), "shorts": q & (sh > .96), "gear": q & (ge > .94)}
    for c in CLS: v = M[c] & ins; m = med(lo, v); R[c] = (m.tolist(), "brief", TGT[c][k - 1].astype(int).tolist(), "max diff %.1f (limit 3)" % np.abs(m - TGT[c][k - 1]).max(), "dE00 to the photo %.1f" % de[v].mean())
    if k == 3: v = M["skin"] & ins; hi, lw = v & (lr[..., 0] > 80), v & (lr[..., 0] < 48); R["skin C highlights / shadows"] = (med(lo, hi).tolist(), "brief [84, 9, 20]", med(lo, lw).tolist(), "brief [44, -11, 0]")
    if verbose: print(f"{'ABC'[k - 1]} (source frame {i}):"); [print("  ", n, *v) for n, v in R.items()]
    return R


def drift_one(a):
    i, d = a; cv2.setNumThreads(1); f = WORK / d / f"{i:04d}.png"
    if not f.exists(): return None
    L = lab(load16(f)); M = cam(i); r = PL.roi(i); M[0, 2] -= r[0]; M[1, 2] -= r[1]; al, ge, sh = [cv2.warpAffine(v, M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for v in classes(i, r)]; q = cv2.erode((al > .98).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; f = lambda m: np.median(L[m], 0).tolist() if m.sum() > 400 else [np.nan] * 3
    near = (cv2.dilate((al > .05).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0) & (np.arange(OH)[:, None] > .62 * OH); return i, f(q & (ge < .04) & (sh < .04)), f(q & (sh > .96)), f(q & (ge > .94)), float(L[near][:, 0].mean())


def drift(d, n):
    with Pool(n) as P: R = [r for r in P.imap(drift_one, [(i, d) for i in PL.used()], chunksize=4) if r]
    fr = np.array([r[0] for r in R]); s = np.array([r[4] for r in R]); d = np.abs(np.diff(s)) / np.diff(fr); print("mean sand L* (lower 38 %% of the shot, without him): range %.1f..%.1f, change per source frame median %.3f p99 %.3f max %.3f at f%d (limit 0.5)" % (s.min(), s.max(), np.median(d), np.percentile(d, 99), d.max(), fr[d.argmax()]))
    t = np.array([r[0] for r in R]) / PL.FPS; T = np.array([ANCHORS[k] / PL.FPS for k in (1, 2, 3)])
    for c, n_ in enumerate(CLS):
        v = np.array([r[1 + c] for r in R]); tgt = np.stack([np.interp(t, T, TGT[n_][:, j]) for j in range(3)], 1); e = v - tgt; print(f"{n_}: minus interpolated target, 5/50/95 % L {np.nanpercentile(e[:, 0], [5, 50, 95]).round(1)} a {np.nanpercentile(e[:, 1], [5, 50, 95]).round(1)} b {np.nanpercentile(e[:, 2], [5, 50, 95]).round(1)} | step between frames p95 {np.nanpercentile(np.abs(np.diff(v, axis=0)), 95, axis=0).round(2)}")
        print("    ", "; ".join(f"t{x}: {np.nanmedian(v[(t >= x) & (t < x + 1)], 0).round(0).astype(int).tolist()}" for x in range(0, 15, 1) if np.isfinite(v[(t >= x) & (t < x + 1)]).any()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--anchors", action="store_true"); ap.add_argument("--drift", action="store_true"); ap.add_argument("--dir", default="crop"); ap.add_argument("--of", type=int, default=3); a = ap.parse_args(); np.set_printoptions(suppress=True)
    if a.anchors: [anchor(load16(WORK / a.dir / f"{ANCHORS[k]:04d}.png"), k) for k in (1, 2, 3)]
    if a.drift: drift(a.dir, a.of)
