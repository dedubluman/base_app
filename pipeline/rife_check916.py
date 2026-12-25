"""RIFE check of the three slow sections on the graded 1080x1920 frames (rife_check.py adapted to the time map of this clip).
  loo   : RIFE(F[i-1], F[i+1], .5) against the REAL frame F[i] in the diver's edge band (twice the real gap: conservative)
  direct: every synthesised output frame: edge sharpness per 48 px tile on the diver relative to the weaker of its two real neighbours
          (a smeared or doubled hand / fin loses gradient energy), and frame-to-frame motion (duplicates).
   python -m pipeline.rife_check916 --loo step | --direct [--of n]"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL
cam = lambda i: np.array(json.loads((WORK / "cam.json").read_text())[str(i)])
from .rife_check import ssim_map, edge_band
SEC = [(4.45, 5.55), (8.65, 9.85), (12.35, 14.12)]; OW, OH = 1080, 1920; CROP, OUT = WORK / "crop", WORK / "out"


def alpha(i):
    a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; M = cam(i); r = PL.roi(i); M[0, 2] -= r[0]; M[1, 2] -= r[1]; return cv2.warpAffine(a, M, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def loo(step):
    import torch; from .rife import RIFE
    torch.set_num_threads(4); net = RIFE(); U = set(PL.used()); R = {}
    for a, b in SEC:
        for i in range(int(a * PL.FPS) + 2, int(b * PL.FPS) - 1, step):
            if not {i - 1, i, i + 1} <= U: continue
            f0, f1, T = [load16(CROP / f"{j:04d}.png") for j in (i - 1, i + 1, i)]; q = luma(net.interp(f0, f1, .5)); t = luma(T); bl = luma(.5 * (f0 + f1)); m = edge_band(alpha(i), 15); s, sb = ssim_map(q, t), ssim_map(bl, t); tl = [float(s[y:y + 64, x:x + 64][m[y:y + 64, x:x + 64]].mean()) for y in range(0, OH, 64) for x in range(0, OW, 64) if m[y:y + 64, x:x + 64].sum() > 500]
            R[i] = dict(rife=float(s[m].mean()), blend=float(sb[m].mean()), worst=float(np.percentile(tl, 5))); print(i, f"t{i / PL.FPS:.2f}", {k: round(v, 3) for k, v in R[i].items()}, flush=True)
    json.dump(R, open(WORK / "rife_loo.json", "w"))


def grad(y): g = cv2.GaussianBlur(y, (0, 0), 1.0); return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def direct_one(a):
    j, i0, i1, f = a; cv2.setNumThreads(1); al = np.maximum(alpha(i0), alpha(i1)); m = cv2.dilate((al > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); q = (slice(y0, y1), slice(x0, x1)); E = []
    for p in (OUT / f"{j:04d}.png", CROP / f"{i0:04d}.png", CROP / f"{i1:04d}.png"): g = grad(luma(load16(p))[q].astype(np.float32)); g[~m[q]] = 0; E.append(cv2.resize(cv2.blur(g, (48, 48)), None, fx=1 / 24, fy=1 / 24, interpolation=cv2.INTER_AREA))
    w = cv2.resize(cv2.blur(m[q].astype(np.float32), (48, 48)), None, fx=1 / 24, fy=1 / 24, interpolation=cv2.INTER_AREA); lo = np.minimum(E[1], E[2]); ok = (w > .35) & (lo > .3 * np.percentile(lo[w > .35], 75)); r = np.where(ok, E[0] / np.maximum(lo, 1e-6), 1.0); k = np.unravel_index(int(r.argmin()), r.shape); return j, i0, f, float(np.median(r[ok])), float(r.min()), float((r[ok] < .8).mean()), (int(x0 + (k[1] + .5) * 24), int(y0 + (k[0] + .5) * 24))


def direct(n):
    T = json.loads((WORK / "timemap.json").read_text())["out"]; J = [(j, *o["s"][0]) for j, o in enumerate(T) if len(o["s"]) == 1 and 0 < o["s"][0][2] < 1 and any(a <= o["u"] / PL.FPS <= b for a, b in SEC)]
    with Pool(n) as P: R = P.map(direct_one, J, chunksize=4)
    for a, b in SEC:
        q = [r for r in R if a <= r[1] / PL.FPS <= b]; w = sorted(q, key=lambda r: r[4])[:6]; print(f"slow {a}-{b}s: {len(q)} RIFE frames, sharpness vs neighbours median {np.median([r[3] for r in q]):.3f}, worst tile p5 {np.percentile([r[4] for r in q], 5):.2f}, frames with > 6 % weak tiles {sum(r[5] > .06 for r in q)}"); print("   weakest:", [(r[0], f"t{r[1] / PL.FPS:.2f}", round(r[4], 2), r[6]) for r in w])
    json.dump(R, open(WORK / "rife_direct.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--loo", type=int); ap.add_argument("--direct", action="store_true"); ap.add_argument("--of", type=int, default=3); a = ap.parse_args()
    if a.loo: loo(a.loo)
    if a.direct: direct(a.of)
