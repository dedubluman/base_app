"""RIFE check of the slow sections on the graded 1080x1920 frames.
  loo    : RIFE(F[i-1], F[i+1], .5) against the REAL frame F[i] in his edge band (twice the real gap: conservative)
  direct : every synthesised output frame of the time map: edge sharpness per 48 px tile on him relative to the weaker of its two real neighbours
           (a smeared or doubled finger, snorkel or patch of foam loses gradient energy)
   python -m pipeline.rife_check916 --loo step | --direct [--of n]"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, alpha916 as AL
SEC = [(0., .7), (2.9, 4.2), (13.8, 16.3), (16.3, 17.7), (17.7, 19.2), (25.7, 26.8)]; OW, OH = AL.OW, AL.OH; CROP, OUT = WORK / "crop_s", WORK / "out"


def ssim_map(a, b):
    ma, mb = cv2.blur(a, (7, 7)), cv2.blur(b, (7, 7)); va, vb = cv2.blur(a * a, (7, 7)) - ma ** 2, cv2.blur(b * b, (7, 7)) - mb ** 2; c = cv2.blur(a * b, (7, 7)) - ma * mb; return ((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))


def alpha(i): a = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0); return np.zeros((OH, OW), np.float32) if a is None else a.astype(np.float32) / 255


def region(a):
    """his edge band, or the whole picture when he is not in it"""
    if a.max() < .5: return np.ones(a.shape, bool)
    m = (a > .5).astype(np.uint8); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)); return (cv2.dilate(m, k) - cv2.erode(m, k)) > 0


def loo(step, th):
    import torch; from .rife import RIFE
    torch.set_num_threads(th); net = RIFE(); U = set(PL.used()); D = PL.dups(); R = {}
    for a, b in SEC:
        for i in range(int(a * PL.FPS) + 2, int(b * PL.FPS) - 1, step):
            if not {i - 1, i, i + 1} <= U or D & {i - 1, i, i + 1}: continue
            f0, f1, T = [load16(CROP / f"{j:04d}.png") for j in (i - 1, i + 1, i)]; q = luma(net.interp(f0, f1, .5)); t = luma(T); bl = luma(.5 * (f0 + f1)); m = region(alpha(i)); s, sb = ssim_map(q, t), ssim_map(bl, t); tl = [(float(s[y:y + 64, x:x + 64][m[y:y + 64, x:x + 64]].mean()), x + 32, y + 32) for y in range(0, OH, 64) for x in range(0, OW, 64) if m[y:y + 64, x:x + 64].sum() > 500]
            R[i] = dict(rife=float(s[m].mean()), blend=float(sb[m].mean()), worst=min(tl)); print(i, f"t{i / PL.FPS:.2f}", {k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in R[i].items()}, flush=True)
    json.dump(R, open(WORK / "rife_loo.json", "w"))


def grad(y): g = cv2.GaussianBlur(y, (0, 0), 1.0); return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def direct_one(a):
    j, i0, i1, f = a; cv2.setNumThreads(1); al = np.maximum(alpha(i0), alpha(i1)); m = cv2.dilate((al > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 if al.max() > .5 else np.ones(al.shape, bool); E = []
    for p in (OUT / f"{j:04d}.png", CROP / f"{i0:04d}.png", CROP / f"{i1:04d}.png"): g = grad(luma(load16(p)).astype(np.float32)); g[~m] = 0; E.append(cv2.resize(cv2.blur(g, (48, 48)), None, fx=1 / 24, fy=1 / 24, interpolation=cv2.INTER_AREA))
    w = cv2.resize(cv2.blur(m.astype(np.float32), (48, 48)), None, fx=1 / 24, fy=1 / 24, interpolation=cv2.INTER_AREA); lo = np.minimum(E[1], E[2]); ok = (w > .35) & (lo > .3 * np.percentile(lo[w > .35], 75)); r = np.where(ok, E[0] / np.maximum(lo, 1e-6), 1.0); k = np.unravel_index(int(r.argmin()), r.shape); return j, i0, f, float(np.median(r[ok])), float(r.min()), float((r[ok] < .8).mean()), (int((k[1] + .5) * 24), int((k[0] + .5) * 24))


def direct(n):
    J = [(j, *o["s"][0]) for j, o in enumerate(PL.tm()["out"]) if 0 < o["s"][0][2] < 1]
    with Pool(n) as P: R = P.map(direct_one, J, chunksize=4)
    for a, b in SEC:
        q = [r for r in R if a <= r[1] / PL.FPS <= b]
        if q: print(f"slow {a}-{b}s: {len(q)} RIFE frames, sharpness vs neighbours median {np.median([r[3] for r in q]):.3f}, worst tile p5 {np.percentile([r[4] for r in q], 5):.2f}, frames with > 6 % weak tiles {sum(r[5] > .06 for r in q)} | weakest", [(r[0], f"t{r[1] / PL.FPS:.2f}", round(r[4], 2), r[6]) for r in sorted(q, key=lambda r: r[4])[:5]])
    json.dump(R, open(WORK / "rife_direct.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--loo", type=int); ap.add_argument("--direct", action="store_true"); ap.add_argument("--of", type=int, default=4); a = ap.parse_args()
    if a.loo: loo(a.loo, a.of)
    if a.direct: direct(a.of)
