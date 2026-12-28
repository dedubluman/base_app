"""Flicker of the grade: consecutive graded pictures are aligned by the optical flow of the ungraded ones; an area that changes colour although the
source did not is a class flip, a hole that opens or closes, or a pumping look.
   python -m pipeline.flicker916 dir [--of n] [--thr dE] [--min px] [--frames a,b]   -> work/flicker.json"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, alpha916 as AL, tested as TS
W, H = AL.OW // 2, AL.OH // 2; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); _c = {}


def get(d, i):
    if (d, i) not in _c:
        if len(_c) > 4: _c.pop(next(iter(_c)))
        x = cv2.resize(load16(WORK / d / f"{i:04d}.png"), (W, H), interpolation=cv2.INTER_AREA); s = cv2.resize(AL.picture(i)[1], (W, H), interpolation=cv2.INTER_AREA); _c[(d, i)] = (cv2.GaussianBlur(TS.lab(x), (0, 0), 2.), cv2.GaussianBlur(TS.lab(s), (0, 0), 2.), (np.clip(luma(s), 0, 1) ** .6 * 255).astype(np.uint8))
    return _c[(d, i)]


def pair(q):
    d, i, j, thr, mn = q; cv2.setNumThreads(1); (g0, s0, y0), (g1, s1, y1) = get(d, i), get(d, j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(y1, y0, None); w = lambda m: cv2.remap(m, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dg, ds = g1 - w(g0), s1 - w(s0); e = np.linalg.norm(dg, axis=2); b = np.linalg.norm(ds, axis=2); bad = (e > thr) & (e > 2.5 * b + 2); a = cv2.imread(str(AL.OUT / f"{j:04d}.png"), 0); him = np.zeros((H, W), bool) if a is None else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA) > 100
    n, lab, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))); B = [(4 * int(st[k, 4]), 2 * int(ce[k, 0]), 2 * int(ce[k, 1]), round(float(np.median(e[lab == k])), 1), "him" if him[lab == k].mean() > .5 else "bg", dg[lab == k].mean(0).round(1).tolist()) for k in range(1, n) if 4 * st[k, 4] >= mn]
    return j, B, float(e[him].mean()) if him.any() else 0., float(b[him].mean()) if him.any() else 0., float(e[~him].mean()), float(b[~him].mean()), dg[~him].mean(0).round(2).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--of", type=int, default=4); ap.add_argument("--thr", type=float, default=5.); ap.add_argument("--min", type=int, default=300); ap.add_argument("--frames"); a = ap.parse_args()
    U = [int(v) for v in a.frames.split(",")] if a.frames else [i for i in PL.used() if (WORK / a.dir / f"{i:04d}.png").exists()]; J = [(a.dir, i, j, a.thr, a.min) for i, j in zip(U[:-1], U[1:]) if j - i <= 5]
    with Pool(a.of) as P: R = P.map(pair, J, chunksize=max(len(J) // (4 * a.of), 1))
    json.dump(R, open(WORK / "flicker.json", "w")); q = np.array([r[2:6] for r in R]); print(f"{len(R)} pairs | mean change per picture, graded (source): him {q[:, 0].mean():.2f} ({q[:, 1].mean():.2f}), background {q[:, 2].mean():.2f} ({q[:, 3].mean():.2f}) | pairs with colour jumps {sum(bool(r[1]) for r in R)}")
    for r in R:
        if r[1]: print("  ", r[0], f"t{r[0] / PL.FPS:.2f}", sorted(r[1], reverse=True)[:4])
