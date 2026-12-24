"""Acceptance measurements on finished 1080x1920 frames (graded crops or the decoded mp4), at the reference photos' own pixel size.
   python -m pipeline.check916 --anchors [dir]      background dE00, copper medians, skin medians on both anchors
   python -m pipeline.check916 --skin [--of n]      skin medians over the whole clip vs the interpolated target (drift, flicker)"""
import argparse, json, sys
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, look as LK, diver as DV, masks as MK
RW, RH = LK.RW, LK.RH; K = PL.FW / RW; OW, OH = 1080, 1920


def cam(i): return np.array(json.loads((WORK / "cam.json").read_text())[str(i)])


def on_ref_grid(img, M):
    """output frame resampled on the reference photo's pixel grid (whole photo size, NaN outside the crop)"""
    s = K / float(np.hypot(M[0, 0], M[1, 0])); b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), .42 * np.sqrt(max(s * s - 1, .01))); inv = np.linalg.inv(np.vstack([M, [0, 0, 1]])); X, Y = LK.grid_xy()
    u, v = inv[0, 0] * X + inv[0, 1] * Y + inv[0, 2], inv[1, 0] * X + inv[1, 1] * Y + inv[1, 2]; o = cv2.remap(b, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); m = 3 * s; return np.clip(o, 0, 1), (u > m) & (u < OW - m) & (v > m) & (v < OH - m)


def anchor(img, rk, pair=None, verbose=True):
    i = ANCHORS[rk]; x0, y, bad, bg, _ = pair or LK.anchor_pair(rk); out, inside = on_ref_grid(img, cam(i)); al = DV.small(cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255, i); ge = DV.small(cv2.imread(str(WORK / "gear" / f"{i:04d}.png"), 0).astype(np.float32) / 255, i)
    X, Y = LK.grid_xy(); L = LK.LINE(); d = L[i] - (Y + .5) / PL.FH; bg = inside & (cv2.dilate((al > .05).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0) & (bg if rk == 2 else True); de = deltaE2000(out, y); lo, lr = LK.to_lab(out), LK.to_lab(y); R = {}
    q = bg & (d < -.015) if rk == 1 else bg; R["bg_dE"] = float(de[q].mean()); R["bg_p95"] = float(np.percentile(de[q], 95)); R["n"] = int(q.sum()); med = lambda a, m: np.median(a[m], 0).round(1).tolist()
    if rk == 1:
        ys, xs = np.nonzero(inside); w = xs.max() - xs.min(); top = ys.min(); r = np.arange(RH)[:, None] * np.ones((1, RW)); c = np.arange(RW)[None] * np.ones((RH, 1)); q = bg & (d > .015); R["surf_dE"] = float(de[q].mean())
        for nm, m in (("top left", (r < top + .05 * RH) & (c < xs.min() + .3 * w)), ("top right", (r < top + .05 * RH) & (c > xs.max() - .3 * w)), ("above line", (d > .02) & (d < .05))): m = m & bg; R[nm] = (med(lo, m), med(lr, m), round(float(np.linalg.norm(np.array(med(lo, m)) - med(lr, m))), 1))
    a_in = cv2.erode(al, np.ones((3, 3), np.uint8)); sk = a_in * (1 - ge); ls = LK.to_lab(x0)[..., 0]
    for nm in DV.REG[rk]: m = DV.region(rk, nm, sk, ls) & inside; R["skin " + nm] = (med(lo, m), DV.TGT[rk][nm], np.abs(np.array(med(lo, m)) - DV.TGT[rk][nm]).max().round(1).item(), int(m.sum())) if m.sum() > 10 else None
    m = (a_in > .95) & inside; R["skin_dE"] = float(de[m & (ge < .15)].mean()); R["gear_dE"] = float(de[m & (ge > .85)].mean())
    if verbose: print(f"ref {rk} (source frame {i}):"); [print("  ", k, v if not isinstance(v, float) else round(v, 2)) for k, v in R.items()]
    return R


def skin_one(a):
    i, d = a; cv2.setNumThreads(1); im = cv2.imread(str(WORK / d / f"{i:04d}.png")); al, ge = [cv2.imread(str(WORK / p / f"{i:04d}.png"), 0) for p in ("alpha", "gear")]
    if im is None or al is None or (al > 200).sum() < 4000: return None
    M = cam(i); r = PL.roi(i); M[0, 2] -= r[0]; M[1, 2] -= r[1]; al, ge = [cv2.warpAffine(v, M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for v in (al, ge)]; m = cv2.erode(((al > 235) & (ge < 40)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; g = cv2.erode(((al > 235) & (ge > 215)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lab = LK.to_lab(im[:, :, ::-1].astype(np.float32) / 255); far = cv2.dilate((al > 5).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0; f = lambda q: np.median(lab[q], 0).tolist() if q.sum() > 400 else [np.nan] * 3; return i, f(m), f(g), lab[far].mean(0).tolist()


def skin(d, n):
    with Pool(n) as P: R = [r for r in P.imap(skin_one, [(i, d) for i in PL.used()], chunksize=6) if r]
    D = DV.Diver(); t = np.array([r[0] for r in R]) / PL.FPS; s = np.array([r[1] for r in R]); g = np.array([r[2] for r in R]); T = np.array([D.target(r[0]) for r in R]); e = s[:, 1:] - T; print("skin a*,b* minus target: mean", np.nanmean(e, 0).round(1), "p5", np.nanpercentile(e, 5, 0).round(1), "p95", np.nanpercentile(e, 95, 0).round(1)); print("gear median Lab over time: mean", np.nanmean(g, 0).round(1), "sd", np.nanstd(g, 0).round(1))
    for a, b in ((0, 4), (4, 7), (7, 10), (10, 14), (14, 17), (22, 26), (26, 28), (28, 31.3)): m = (t >= a) & (t < b); print(f"  t {a}-{b}: skin Lab", np.nanmedian(s[m], 0).round(1), "gear", np.nanmedian(g[m], 0).round(1), "| frame-to-frame |d| skin", np.nanmedian(np.abs(np.diff(s[m], axis=0)), 0).round(2)) if m.sum() > 3 else None
    np.save(WORK / "skin_track.npy", np.concatenate([np.array([r[0] for r in R])[:, None], s, g], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--anchors", action="store_true"); ap.add_argument("--skin", action="store_true"); ap.add_argument("--dir", default="crop"); ap.add_argument("--of", type=int, default=3); a = ap.parse_args()
    if a.anchors: [anchor(load16(WORK / a.dir / f"{ANCHORS[rk]:04d}.png"), rk) for rk in (2, 1)]
    if a.skin: skin(a.dir, a.of)
