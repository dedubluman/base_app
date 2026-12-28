"""spill, halo and smoothness of the graded pictures. python -m dive.gqa n [frames]"""
import sys, json, pickle
import numpy as np, cv2
from multiprocessing import Pool
from pipeline.common import *
from pipeline import tested as T
from . import grade as GR, cam as CM, sam_np as SM
E_ = GR.ELL
def comps(m): return cv2.connectedComponentsWithStats(m.astype(np.uint8))
def one(i):
    cv2.setNumThreads(1); C = json.loads((WORK / "cam.json").read_text()); c = C[str(i)]; X, Y = CM.xy(c); a = cv2.imread(str(WORK / "crop" / f"{i:04d}_a.png"), 0).astype(np.float32) / 255; g = T.lab(load16(WORK / "crop" / f"{i:04d}.png")); s = T.lab(np.clip(GR.warp(load16(WORK / "den" / f"{i:04d}.png"), X, Y, c["w"] / 1080), 0, 1)); b = a > .5; f = []
    near = cv2.dilate((a > .02).astype(np.uint8), E_(5)) > 0; P, d = SM.water(cv2.resize(s, (540, 960), interpolation=cv2.INTER_AREA), cv2.resize(near.astype(np.uint8), (540, 960), interpolation=cv2.INTER_NEAREST) > 0, 3); P = cv2.resize(P, (1080, 1920)); D = np.linalg.norm(cv2.GaussianBlur(s, (0, 0), 1.2) - P, axis=2)
    Z = np.load(WORK / "sam" / f"{i}.npz"); ex = np.maximum.reduce([GR.at(full(Z, n), X, Y) for n in ("snorkel mask", "flipper", "swim fin")]); ex = cv2.dilate((ex > .3).astype(np.uint8), E_(12)) > 0
    n, l, st, ce = comps(cv2.morphologyEx((b & (D < 4) & ~ex).astype(np.uint8), cv2.MORPH_OPEN, E_(2)))
    for k in range(1, n):
        if st[k, 4] >= 150: f.append(("spill", int(st[k, 4]), int(ce[k][0]), int(ce[k][1])))
    dt = cv2.distanceTransform((a < .02).astype(np.uint8), cv2.DIST_L2, 5); r1, r2 = (dt >= 2) & (dt <= 10), (dt >= 15) & (dt <= 30); B = lambda z, m, sg: cv2.GaussianBlur(z * m, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3); h = []
    m1, m2 = r1.astype(np.float32), r2.astype(np.float32); ok = r1 & (cv2.GaussianBlur(m2, (0, 0), 14) > .06) & (cv2.GaussianBlur(m1, (0, 0), 14) > .06); y1, y2, z1, z2 = B(g[..., 0], m1, 14), B(g[..., 0], m2, 14), B(s[..., 0], m1, 14), B(s[..., 0], m2, 14); base = y2; gain = np.interp(z2, [10, 30, 60, 90], [1.3, 1.6, 1.7, 1.7]); ex_ = (np.abs(y1 - y2) - gain * np.abs(z1 - z2))[ok]; bright = ((y1 - y2) - gain * np.maximum(z1 - z2, 0))[ok]
    halo = (round(float(np.percentile(ex_, 99)), 2), round(float(np.percentile(bright, 99)), 2)); n, l, st, ce = comps(ok & ((y1 - y2) - gain * np.maximum(z1 - z2, 0) > 3.5))
    for k in range(1, n):
        if st[k, 4] >= 150: f.append(("halo", int(st[k, 4]), int(ce[k][0]), int(ce[k][1])))
    w = dt > 40; sp = (g[..., 0] - cv2.medianBlur(g[..., 0].astype(np.float32), 5) > 25) & (s[..., 0] - cv2.medianBlur(s[..., 0].astype(np.float32), 5) < 8); 
    if sp.sum() > 5: yy, xx = np.nonzero(sp); f.append(("speck", int(sp.sum()), int(xx.mean()), int(yy.mean())))
    warm = (dt > 3) & (g[..., 1] > 0); 
    if warm.sum() > 50: f.append(("warm water", int(warm.sum())))
    return i, f, halo, [round(float(v), 2) for v in g[w].mean(0)], [round(float(v), 2) for v in g[a > .9].mean(0)]
def full(Z, n):
    p = Z[f"p{SM.PARTS.index(n)}"].astype(np.float32) / 255; x0, y0, x1, y1 = [v / 4 for v in Z["cb"]]; o = np.zeros((840, 960), np.float32); x0, y0, x1, y1 = map(int, (x0, y0, x1, y1)); o[y0:y1, x0:x1] = cv2.resize(p, (x1 - x0, y1 - y0)); return o
if __name__ == "__main__":
    F = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else CM.used()
    with Pool(int(sys.argv[1])) as P: R = P.map(one, F)
    for i, f, h, *_ in R:
        if f: print(i, f"t{i / 15:.2f}", f)
    print("halo p99 worst", sorted([(r[2][1], r[0]) for r in R])[-3:])
    if len(R) > 20:
        from scipy.ndimage import gaussian_filter1d as G
        for nm, k in (("water", 3), ("him", 4)): S = np.array([r[k] for r in R]); q = S - G(S, 2, axis=0, mode="nearest"); j = np.abs(q).argmax(0); print(nm, "largest single-picture deviation L a b", np.abs(q).max(0).round(2), "at", [R[v][0] for v in j], "range", S.min(0), S.max(0))
