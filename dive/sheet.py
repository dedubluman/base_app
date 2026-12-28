"""test sheet: outline on brightened close-ups + A and B beside their photos (render without stabiliser)"""
import sys, json, pickle
import numpy as np, cv2
from multiprocessing import Pool
from pipeline.common import *
import divecam
from . import grade as GR, cam as CM
TS_ = [12, 21, 39, 75, 128, 180, 222, 241, 258]
def cam0(i): x, y, w = divecam.crop(i / 15.); return dict(x=float(x), y=float(y), w=float(w), dx=0., dy=0., r=0.)
def one(i):
    cv2.setNumThreads(1); R = pickle.load(open(WORK / "looks.pkl", "rb")); C = {str(i): cam0(i)}; o, sh, a, q = GR.render(i, R, C, True); s = q["s"]; v = np.clip(q["rgb"], 0, 1) ** .5
    b = (a > .5).astype(np.uint8); ed = cv2.morphologyEx(b, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0; v = v.copy(); v[ed] = (1, .1, .1); cl = q["cl"]
    tint = v * .45 + .55 * cl * b[..., None] + (1 - b[..., None]) * .55 * v; return i, v, o, tint, a, float(np.abs(a - s).mean())
if __name__ == "__main__":
    with Pool(3) as P: R = {r[0]: r for r in P.map(one, TS_)}
    f = lambda x, w, h: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA); u8 = lambda x: (np.clip(x[..., ::-1], 0, 1) * 255).astype(np.uint8); W, H = 400, 711; rows = [[], [], []]
    for i in TS_:
        _, v, o, t, a, _2 = R[i]; ys, xs = np.nonzero(a[:1500] > .5); im = v
        rows[0].append(f(v[180:1720], W, 570)); rows[1].append(f(o, W, H)); rows[2].append(f(t, 260, 462))
    top = np.concatenate(rows[0], 1); mid = np.concatenate(rows[1], 1); low = np.concatenate(rows[2], 1); refs = []
    for r, i in (("A", 21), ("B", 241)): g = cv2.imread(str(REPO / f"input/ref_{r}.jpg"))[..., ::-1].astype(np.float32) / 255; X, Y = CM.xy(cam0(i)); refs.append(f(GR.at(GR.unborder(g), X, Y), 260, 462))
    low = np.concatenate([low, *refs], 1); low = np.pad(low, ((0, 0), (0, max(0, top.shape[1] - low.shape[1])), (0, 0)))[:, :top.shape[1]]; cv2.imwrite(str(WORK / "sheet1.png"), u8(np.concatenate([top, mid, low], 0)))
