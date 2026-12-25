"""Seabed evidence steadied over time. Every picture has its own SAM answer for rock, seagrass and seabed, but the same patch of a hazy wall is seen as
rock in one picture and as water in the next. Here the answers of the pictures within +-0.35 s are averaged along the optical flow (only where the
pictures match and he does not hide the place). The edges still come from the picture itself (render916.seabed).
   python -m pipeline.bedt k n   -> work/bed/NNNN_t.png (270x480, output space)"""
import sys, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, alpha916 as AL, lookt as LT, tested as TS
W, H = AL.OW // 2, AL.OH // 2; FAR, SIG, STEP = .35, .13, .03; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); _c = {}
used = lambda: [i for i in PL.used() if (WORK / "bed" / f"{i:04d}.npz").exists()]


def get(i):
    """(brightness, own seabed answer, 1 where he does not hide it), half output size"""
    if i not in _c:
        if len(_c) > 40: _c.pop(next(iter(_c)))
        M = AL.cam(i); u = (X + .5) * 2 - .5; v = (Y + .5) * 2 - .5; sx, sy = M[0, 0] * u + M[0, 1] * v + M[0, 2], M[1, 0] * u + M[1, 1] * v + M[1, 2]; p = LT.proxy(i); y = cv2.remap(luma(p).astype(np.float32), ((sx + .5) * TS.W / PL.FW - .5).astype(np.float32), ((sy + .5) * TS.H / PL.FH - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m, cb = MK.bed288(i); s = AL.from288(m, cb.astype(float), sx, sy, .8); a = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0) if i / PL.FPS < PL.GONE + .1 else None; o = np.ones((H, W), np.float32) if a is None else 1 - np.clip(cv2.GaussianBlur((cv2.dilate(cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA), MK.ELL(8)) > 20).astype(np.float32), (0, 0), 2), 0, 1)
        _c[i] = ((np.clip(y, 0, 1) ** .6 * 255).astype(np.uint8), s, o)
    return _c[i]


def steady(i, U):
    y, s, o = get(i); num, den = 1.5 * s * np.maximum(o, .05), 1.5 * np.maximum(o, .05); yb = cv2.GaussianBlur(y.astype(np.float32), (0, 0), 2); last = {}
    for j in sorted((j for j in U if j != i and abs(j - i) / PL.FPS <= FAR), key=lambda j: abs(j - i)):
        dt = abs(j - i) / PL.FPS
        if dt - last.get(j > i, 0) < STEP and (j > i) in last: continue
        last[j > i] = dt; yj, sj, oj = get(j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(y, yj, None); mx, my = X + f[..., 0], Y + f[..., 1]; r = lambda m: cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w = np.exp(-.5 * (dt / SIG) ** 2 - .5 * ((r(cv2.GaussianBlur(yj.astype(np.float32), (0, 0), 2)) - yb) / 9) ** 2) * r(oj) * ((mx > -8) & (mx < W + 8) & (my > -8) & (my < H + 8)); num += w * r(sj); den += w
    return num / den


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2]); cv2.setNumThreads(1); U = used(); t0 = time.time(); mine = np.array_split(np.array(U, int), n)[k].tolist(); d = []
    for i in mine: q = steady(i, U); d.append(float(np.abs(q - get(i)[1]).mean())); p = WORK / "bed" / f"{i:04d}_t.png"; t = p.with_name(f"tmp_{p.name}"); cv2.imwrite(str(t), (cv2.resize(q, (W // 2, H // 2), interpolation=cv2.INTER_AREA) * 255 + .5).astype(np.uint8)); t.rename(p)
    print(f"[bed{k}] {len(mine)} pictures {time.time() - t0:.0f}s, mean change {np.mean(d):.3f}")
