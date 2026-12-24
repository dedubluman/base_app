"""What the looks need over time, measured on the full-frame 1060x928 proxies of the used pictures:
c(t) = cast() of the open water, smoothed ~0.5 s, tied to the fitted values at A and B and never decreasing between them -> w(t);
low-pass maps for base(): each picture's own one and one smoothed over time (sigma 0.25 s; only maps that look alike are mixed, so the roll-over
and the whip do not ghost).   python -m pipeline.lookt --cast k n | --join n | --low k n | --smooth k n"""
import argparse, json, pickle, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, tested as TS
F = PL.FPS; OD = WORK / "low"; SW, SH = TS.W // TS.S, TS.H // TS.S; PX, PY = np.meshgrid((np.arange(TS.W, dtype=np.float32) + .5) * PL.FW / TS.W - .5, (np.arange(TS.H, dtype=np.float32) + .5) * PL.FH / TS.H - .5)
proxy = lambda i: (np.load(WORK / "px" / f"{i:04d}.npy") * (1 / 65535.)).astype(np.float32)


def bad(i, grow=15):
    """him and the stick on the proxy, dilated by ~15 px"""
    from .alpha916 import from288
    if i / F >= PL.GONE + .1: return np.zeros((TS.H, TS.W), bool)
    p = WORK / "sam" / f"{i:04d}.npz"; m = np.zeros((TS.H, TS.W), np.float32)
    if p.exists():
        z = MK.load(i)
        if "det" in z: m = from288(np.maximum(MK.combine(z), z[f"p{MK.STK}"] / 255. * (max(z[f"s{MK.STK}"].tolist(), default=0) >= .3)), z["cb"].astype(float), PX, PY); f = WORK / "stick" / f"{i:04d}.json"; s = json.loads(f.read_text()) if f.exists() else MK.stick_fit(i, z); m = np.maximum(m, MK.tube_full(s)) if s else m
    else: b = PL.box_at(i); m = ((PX > b[0]) & (PX < b[2]) & (PY > b[1]) & (PY < b[3]) | (PY > 1250) & (PX > 1950 + (PY - 1500) * .15) & (PX < 2460 + (PY - 1500) * .5)).astype(np.float32)
    return cv2.dilate((m > .3).astype(np.uint8), MK.ELL(grow)) > 0


def cast_all(k, n): R = {i: TS.cast(proxy(i), bad(i)).tolist() for i in PL.used()[k::n]}; (WORK / f"cast_{k}.json").write_text(json.dumps(R)); print("cast", k, len(R))


def join(n):
    R = {}
    for k in range(n): R.update({int(i): v for i, v in json.loads((WORK / f"cast_{k}.json").read_text()).items()})
    from .cam916 import loess
    M = pickle.load(open(WORK / "looks.pkl", "rb")); fr = np.array(sorted(R)); c = np.array([R[i] for i in fr]); t = fr / F; tA, tB = ANCHORS[1] / F, ANCHORS[2] / F; q = t < 17.; s = np.stack([loess(t[q], c[q, j], t[q], .25, 1) for j in (0, 1)], 1); sA, sB = [np.array([np.interp(x, t[q], s[:, j]) for j in (0, 1)]) for x in (tA, tB)]; f = np.clip((t[q] - tA) / (tB - tA), 0, 1)[:, None]
    e = np.exp(-np.maximum(tA - t[q], 0) / .5)[:, None]; s = s + e * (1 - f) * (M["cA"] - sA) + f * (M["cB"] - sB); w = np.clip((s[:, 0] - M["cA"][0]) / (M["cB"][0] - M["cA"][0]), 0, 1); w[t[q] <= tA] = 0; w = np.maximum.accumulate(w); w[t[q] >= tB] = 1
    out = {str(i): dict(c=[float(np.interp(i / F, t[q], s[:, j])) for j in (0, 1)], w=float(np.interp(i / F, t[q], w)) if i / F < tB else 1.) for i in fr}; (WORK / "cast.json").write_text(json.dumps(out)); print("c (raw -> smoothed) and w:", {x: ([round(float(np.interp(x, t, c[:, 0])), 2), round(float(np.interp(x, t[q], s[:, 0])), 2)], round(float(np.interp(x, t[q], w)), 2)) for x in (0, 1, 2, 3.5, 5.5, 8.7, 12, 15.1, 16)}, "| raw noise", np.abs(np.diff(c[q, 0], 2)).mean().round(3))


def own_low(i, C=None, M=None):
    """lowpass() of the picture (before A: at A's depth), with the parts deep inside him filled from farther away; and its validity"""
    x = proxy(i); C = C or json.loads((WORK / "cast.json").read_text()); M = M or pickle.load(open(WORK / "looks.pkl", "rb")); b = bad(i)
    if i < ANCHORS[1]: x = TS.to_cast(x, C[str(i)]["c"], M["cA"])
    L = TS.lab(x); l = TS.lowpass(L, b); v = (TS.small(b) < .01).astype(np.float32); n = TS.blur(v, 3.); S = TS.small(L) * v[..., None]; f = l.copy(); done = n > .02
    for s in (7, 15, 35, 80): m = TS.blur(v, s); q = ~done & (m > .03); f[q] = (TS.blur(S, s) / np.maximum(m, 1e-4)[..., None])[q]; done |= q
    a = np.clip((n - .004) / .02, 0, 1)[..., None]; return (l * a + f * (1 - a)).astype(np.float32), n


def low_all(k, n):
    OD.mkdir(exist_ok=True); C = json.loads((WORK / "cast.json").read_text()); M = pickle.load(open(WORK / "looks.pkl", "rb"))
    for i in PL.used()[k::n]: l, v = own_low(i, C, M); np.savez(OD / f"tmp{k}.npz", l=l, n=v); (OD / f"tmp{k}.npz").rename(OD / f"{i:04d}.npz")
    print("low", k, "done")


def smooth(k, n, sig=.25, tau=4.):
    U = np.array(PL.used()); idx = np.array_split(np.arange(len(U)), n)[k]; C = {}
    def get(i):
        if i not in C: z = np.load(OD / f"{i:04d}.npz"); C[i] = (z["l"], np.clip(z["n"] / .15, .02, 1))
        return C[i]
    for q in idx:
        i = U[q]; nb = [j for j in U if abs(j - i) <= 2.6 * sig * F]; l0, _ = get(i); acc, wa = 0, 0
        for j in nb: l, v = get(j); d = ((l - l0) ** 2).sum(-1); w = np.exp(-.5 * ((j - i) / F / sig) ** 2) * np.exp(-.5 * d / tau ** 2) * v; acc = acc + l * w[..., None]; wa = wa + w
        np.save(OD / f"{i:04d}_s.npy", (acc / wa[..., None]).astype(np.float32)); [C.pop(j) for j in [j for j in C if j < i - 2.8 * sig * F]]
    print("smooth", k, "done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(q, nargs=2, type=int) for q in ("--cast", "--low", "--smooth")]; ap.add_argument("--join", type=int); a = ap.parse_args(); cv2.setNumThreads(1)
    if a.cast: cast_all(*a.cast)
    if a.join: join(a.join)
    if a.low: low_all(*a.low)
    if a.smooth: smooth(*a.smooth)
