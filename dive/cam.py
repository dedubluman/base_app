"""Water-background stabiliser folded into divecam.crop(). python -m dive.cam track | plan"""
import sys, json
import numpy as np, cv2
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from pipeline.common import *
import divecam
FPS = 15.; q = 4; OW, OH = 1080, 1920; LIM, ROLL = 20., .4
def used(): return json.loads((WORK / "used.json").read_text())


def small(i):
    r = cv2.resize(load16(WORK / "den" / f"{i:04d}.png"), (960, 840), interpolation=cv2.INTER_AREA); y = luma(r).astype(np.float32); y = y - cv2.GaussianBlur(y, (0, 0), 12)
    y = y / np.sqrt(cv2.GaussianBlur(y * y, (0, 0), 25) + 4e-5); m = cv2.imread(str(WORK / "mask" / f"{i:04d}.png"), 0); m = cv2.dilate(cv2.resize(m, (960, 840), interpolation=cv2.INTER_AREA), np.ones((21, 21), np.uint8)) < 20
    return np.clip(128 + 45 * cv2.GaussianBlur(y, (0, 0), 1.2), 0, 255).astype(np.uint8), m.astype(np.uint8) * 255


def pair(a):
    i, j = a; cv2.setNumThreads(1); (A, ma), (B, mb) = small(i), small(j); p = cv2.goodFeaturesToTrack(A, 1500, .01, 9, mask=ma)
    lk = dict(winSize=(41, 41), maxLevel=4); n, s, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **lk); r, s2, _ = cv2.calcOpticalFlowPyrLK(B, A, n, None, **lk); ok = (s & s2).ravel().astype(bool) & (np.linalg.norm((r - p)[:, 0], axis=1) < .7); p, n = p[ok, 0], n[ok, 0]
    if len(p) < 30: return i, j, 0., 0., 0., 0
    c = np.array([480, 420.]); M, inl = cv2.estimateAffinePartial2D(p - c, n - c, ransacReprojThreshold=2.5, maxIters=5000); return i, j, float(M[0, 2] * q), float(M[1, 2] * q), float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), int(inl.sum())


def him(i):
    m = cv2.imread(str(WORK / "mask" / f"{i:04d}.png"), 0) > 127; c = cv2.imread(str(WORK / "cls" / f"{i:04d}.png"))[..., ::-1]; y, x = np.nonzero(m[:1150] & (c[:1150, :, 0] > 127)); return np.array([x.mean() * 2, y.mean() * 2])


def plan():
    T = json.loads((WORK / "track.json").read_text()); U = used(); d = np.array([t[2:5] for t in T]); n = np.array([t[5] for t in T]); P = np.concatenate([np.zeros((1, 3)), np.cumsum(d, 0)]); H = np.array([him(i) for i in U]); C = np.array([np.array(divecam.crop(i / FPS)) for i in U]); f = lambda v: v - G(v, 3.2, axis=0, mode="nearest")
    J, Jh = f(P), f(H); best = None                       # a shift of the crop by s * jitter calms the water by s and moves him by the same amount
    for s in np.arange(0, 1.01, .05): b, h = f(P - s * J)[:, :2], f(H - s * J[:, :2]); r = (np.sqrt((b ** 2).sum(1).mean()), np.sqrt((h ** 2).sum(1).mean())); c = r[0] ** 2 + r[1] ** 2; best = min(best or (9e9,), (c, float(s), r))
    s = best[1]; z = s * J; z[:, :2] = LIM * np.tanh(z[:, :2] / LIM); z[:, 2] = ROLL * np.tanh(z[:, 2] / ROLL)
    print("tracked points median/min", np.median(n), n.min(), "| jitter rms px water", round(float(np.sqrt((J[:, :2] ** 2).sum(1).mean())), 2), "him", round(float(np.sqrt((Jh ** 2).sum(1).mean())), 2), "| strength", round(s, 2), "-> water, him", [round(float(v), 2) for v in best[2]], "| max shift, roll", np.abs(z).max(0).round(2))
    o = {}
    for k, i in enumerate(U): x, y, w = C[k]; o[str(i)] = dict(x=float(np.clip(x, 0, 3840 - w)), y=float(np.clip(y, 0, 3360 - w * 16 / 9)), w=float(w), dx=float(z[k, 0]), dy=float(z[k, 1]), r=float(z[k, 2]))
    # widen or shift smoothly where he comes closer than 2.5 % to a side (not the stick), and where the warped picture would leave the source
    add = np.zeros((len(U), 2)); low = 0
    for it in range(9):
        need = np.zeros((len(U), 3)); mg = []
        for k, i in enumerate(U):
            c = o[str(i)]; w, h = c["w"], c["w"] * 16 / 9; m = cv2.imread(str(WORK / "mask" / f"{i:04d}.png"), 0) > 127; cl = cv2.imread(str(WORK / "cls" / f"{i:04d}.png"))[..., ::-1]; top = c["y"] + c["dy"]; b = body(m, cl, i)
            x0, y0, x1, y1 = b; L, R, Tp = x0 - (c["x"] + c["dx"]), c["x"] + c["dx"] + w - x1, y0 - top; mg.append(min(L / w, R / w, Tp / h)); e = .027 * w
            if L + R < 2.15 * e: need[k, 2] = 2.15 * e - (L + R); need[k, 0] = (L - R) / 2
            elif L < e: need[k, 0] = L - 1.02 * e
            elif R < e: need[k, 0] = 1.02 * e - R
            if Tp < .027 * h: need[k, 1] = Tp - .027 * h
        print("round", it, "smallest margin %", round(100 * min(mg), 2), "at t", round(U[int(np.argmin(mg))] / FPS, 2), "below 2.5 %:", sum(v < .025 for v in mg))
        if min(mg) >= .025 or it == 8: break
        from scipy.ndimage import maximum_filter1d as MX
        wd = G(MX(need[:, 2], 13), 3)
        for k, i in enumerate(U): c = o[str(i)]; w2 = min(c["w"] + float(wd[k]), 3360 * 9 / 16); c["x"] -= (w2 - c["w"]) / 2; c["y"] -= (w2 - c["w"]) * 8 / 9; c["w"] = w2
        for a in (0, 1): neg, pos = G(MX(np.maximum(-need[:, a], 0), 13), 3), G(MX(np.maximum(need[:, a], 0), 13), 3); sh = pos - neg; [o[str(i)].__setitem__("xy"[a], o[str(i)]["xy"[a]] + float(sh[k])) for k, i in enumerate(U)]
        for i in U: c = o[str(i)]; c["x"] = float(np.clip(c["x"], 0, 3840 - c["w"])); c["y"] = float(np.clip(c["y"], 0, 3360 - c["w"] * 16 / 9))
    out = 0
    for i in U:                                                                  # corners stay inside the source: no borders
        c = o[str(i)]
        for _ in range(20):
            X, Y = xy(c, np.array([[0, OW], [0, OW]], np.float32), np.array([[0, 0], [OH, OH]], np.float32)); e = [min(X.min(), 0), min(Y.min(), 0), max(X.max() - 3840, 0), max(Y.max() - 3360, 0)]
            if max(map(abs, e)) < .5: break
            c["dx"] -= e[0] + e[2]; c["dy"] -= e[1] + e[3]; out += 1
    print("frames pushed back inside:", out); (WORK / "cam.json").write_text(json.dumps(o, default=float))


def body(m, cl, i):
    """box of him without the stick: opened mask, the part below the ring that belongs to the tube left out"""
    b = m.copy(); g = json.loads((WORK / "tube.json").read_text()).get(str(i)) if (WORK / "tube.json").exists() else None
    if g: Y, X = np.mgrid[0:1680, 0:1920]; b &= ~((Y > g[4]) & (X > g[0] + g[1] * Y - 8) & (X < g[2] + g[3] * Y + 8))
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(b); k = [j for j in range(1, n) if st[j, 4] > 300]; b = np.isin(lb, k); y, x = np.nonzero(b); return x.min() * 2, y.min() * 2, x.max() * 2 + 2, y.max() * 2 + 2


def xy(c, X=None, Y=None):
    """output pixel -> source px of one picture"""
    if X is None: X, Y = np.meshgrid(np.arange(OW, dtype=np.float32) + .5, np.arange(OH, dtype=np.float32) + .5)
    s = c["w"] / OW; u, v = (X - OW / 2) * s, (Y - OH / 2) * s; a = np.radians(c["r"]); cx, cy = c["x"] + c["dx"] + c["w"] / 2, c["y"] + c["dy"] + c["w"] * 8 / 9
    return (cx + u * np.cos(a) - v * np.sin(a)).astype(np.float32), (cy + u * np.sin(a) + v * np.cos(a)).astype(np.float32)


if __name__ == "__main__":
    if sys.argv[1] == "track":
        U = used()
        with Pool(4) as P: T = P.map(pair, list(zip(U[:-1], U[1:])), chunksize=4)
        (WORK / "track.json").write_text(json.dumps(T, default=float))
    plan()
