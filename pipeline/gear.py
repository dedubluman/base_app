"""Gear map (shorts, fins, mask, snorkel, hair, watch) inside the diver, per frame, ROI size, 8 bit -> work/gear/NNNN.png.
SAM's part masks of THAT frame decide first; the source luminance decides where SAM is silent (black gear is darker than skin: AUC 1.0 on the sand,
0.93 near the surface).  gear = sigmoid((T - L) / tau + SAM gear - SAM skin).  Only the scalar T (midpoint between the two classes)
is smoothed over time, never a mask.      python -m pipeline.gear --stats | --run k n"""
import argparse, json
import numpy as np, cv2
from scipy.ndimage import gaussian_filter1d, median_filter
from .common import *
from . import plan as PL, masks as MK, look as LK
GEAR = ["shorts", "fin", "snorkel mask", "snorkel", "hair", "wristwatch"]; MINS = dict(shorts=.35, fin=.30, hair=.40, snorkel=.35, wristwatch=.40); MINS["snorkel mask"] = .35
OUT = WORK / "gear"


WGT = dict(shorts=5.0, fin=5.0, hair=5.5, snorkel=3.2, wristwatch=3.2); WGT["snorkel mask"] = 3.2          # confident shorts / fin / hair outvote the luminance cue (clipped at 4)


def sam_gear(i, z):
    """evidence of the SAM parts: gear (0..5.5, detector score decides how loud) and skin (0..1; only where no gear part speaks)"""
    P = MK.parts(i, z); g = s = None; big = (MK.combine(z) > 127).sum()
    for n in GEAR:
        m, sc = P[n]
        if m is None or not len(np.atleast_1d(sc)) or np.max(sc) < MINS[n]: continue
        if (z[f"p{MK.PARTS.index(n)}"] > 127).sum() / max(big, 1) > (.45 if n in ("shorts", "fin") else .22): continue      # a "part" that swallows the body is a miss
        q = m * WGT[n] * float(np.clip((np.max(sc) - .22) / .33, .25, 1)); g = q if g is None else np.maximum(g, q)
    m, sc = P["skin"]
    if m is not None and len(np.atleast_1d(sc)) and np.max(sc) > .3: s = m * float(np.clip(.4 + np.max(sc), 0, 1))
    r = PL.roi(i); zero = np.zeros((r[3] - r[1], r[2] - r[0]), np.float32); g = zero if g is None else g; s = zero if s is None else s * (1 - np.clip(g / 4, 0, 1)); return g, s


def lum(i): L = LK.to_lab(load16(WORK / "roi" / f"{i:04d}.png"))[..., 0]; return L


def stats(k, n):
    cv2.setNumThreads(1); R = {}
    for i in PL.used()[k::n]:
        p = WORK / "sam" / f"{i:04d}.npz"
        if not p.exists(): continue
        z = MK.load(i)
        if "det" not in z: continue
        sm = MK.sam_mask(i, z)
        if sm is None: continue
        ys, xs = np.nonzero(sm > .5); q = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)); a = cv2.erode((sm[q] > .8).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; g, s = [v[q] for v in sam_gear(i, z)]; L = lum(i)[q]; mg, ms = a & (g > 2.5), a & (s > .6) & (g < .6)
        if mg.sum() < 120 or ms.sum() < 300: continue
        u, v = L[mg], L[ms]; t = np.linspace(np.median(u), np.median(v), 41); e = [(u > c).mean() + (v < c).mean() for c in t]; e = np.array(e); best = t[e <= e.min() + .01].mean(); R[i] = [float(np.median(u)), float(np.median(v)), float(best), float(e.min())]
    (WORK / f"gear_stats_{k}.json").write_text(json.dumps(R)); print("gear stats", k, len(R))


def thresholds():
    R = {}
    for p in WORK.glob("gear_stats_*.json"): R.update({int(k): v for k, v in json.loads(p.read_text()).items()})
    fr = np.array(sorted(R)); v = np.array([R[i] for i in fr]); ok = (v[:, 1] - v[:, 0] > 3) & (v[:, 3] < .5); fr, v = fr[ok], v[ok]; med = median_filter(v[:, :3], (9, 1), mode="nearest"); T = {}
    for i in PL.used(): w = np.exp(-.5 * ((fr - i) / 10.0) ** 2) + 1e-9 * (np.abs(fr - i) == np.abs(fr - i).min()); m = (w[:, None] * med).sum(0) / w.sum(); T[i] = (m[2], np.clip((m[1] - m[0]) / 12, .8, 3.0))
    return T, fr, v


def run(k, n, frames=None):
    cv2.setNumThreads(1); OUT.mkdir(exist_ok=True); T, _, _ = thresholds()
    for i in frames or PL.used()[k::n]:
        r = PL.roi(i); o = np.zeros((r[3] - r[1], r[2] - r[0]), np.float32); z = MK.load(i); sm = MK.sam_mask(i, z)
        if sm is not None:
            f = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0); ys, xs = np.nonzero(np.maximum(sm, f / 255. if f is not None else 0) > .3); p = 14; q = (slice(max(ys.min() - p, 0), ys.max() + p), slice(max(xs.min() - p, 0), xs.max() + p)); g, s = [v[q] for v in sam_gear(i, z)]; L = lum(i)[q]; Ls = cv2.GaussianBlur(L, (0, 0), 1.0); t, tau = T[i]
            e = np.clip((t - Ls) / tau, -4, 4) + g - 3.2 * s; o[q] = 1 / (1 + np.exp(-1.3 * e)); o[q] = guided_filter(L / 100, o[q], 3, 2e-4)
        cv2.imwrite(str(OUT / f"{i:04d}.png"), (np.clip(o, 0, 1) * 255 + .5).astype(np.uint8))
    print("gear", k, "done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", nargs=2, type=int); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--show", action="store_true"); a = ap.parse_args()
    if a.stats: stats(*a.stats)
    if a.show: T, fr, v = thresholds(); print("frames with both classes", len(fr)); [print(i, v[j].round(2), "T %.1f tau %.2f" % T[i]) for j, i in enumerate(fr) if j % max(len(fr) // 25, 1) == 0]
    if a.run: run(*a.run)
