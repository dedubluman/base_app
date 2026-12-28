"""Fit the three looks of the brief (tested.fit_sea on A and B, tested.fit_reef on C) and the gear transform; print dE00 on the registered photos.
Needs work/pair_k.npz (registered pairs) and work/fit_masks.npz (body_k, stick_k, skin_k, gear_k, seabed, water).   python -m pipeline.fitlooks"""
import pickle
import numpy as np, cv2
from .common import *
from . import tested as TS, gearfit as GF
E = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2)
to_rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
dil = lambda m, r: cv2.dilate(m.astype(np.uint8), E(r)) > 0
ero = lambda m, r: cv2.erode(m.astype(np.uint8), E(r)) > 0


def guided_ch(l, k=1.):
    """a*, b* smoothed with the luminance as guide (~3k px)"""
    r = max(2, int(round(3 * k))); o = l.copy(); o[..., 1:] = guided_filter(l[..., 0] / 100, l[..., 1:], r, 1e-3); return o


def main():
    Q = np.load(WORK / "fit_masks.npz"); M = {}; out = {}
    for k, n in ((1, "A"), (2, "B")):
        p = np.load(WORK / f"pair_{k}.npz"); x, y, v = p["x"], p["y"], p["valid"]; bad = dil(Q[f"body_{k}"] | Q[f"stick_{k}"], 6) | ~v; X, Y = TS.lab(x), TS.lab(y); M[n] = TS.fit_sea(X, Y, bad); M["c" + n] = TS.cast(x, bad)
        l = TS.lowpass(X, bad); o = TS.sea(M[n], X, TS.big(TS.base(M[n], l)), TS.big(l)); q = ~dil(Q[f"body_{k}"] | Q[f"stick_{k}"], 8) & v; q[:3] = q[-3:] = False; q[:, :3] = q[:, -3:] = False
        d0, d1 = deltaE2000(x, y), deltaE2000(to_rgb(o), y); print(f"SEA {n}: dE00 background {d0[q].mean():.2f} -> {d1[q].mean():.2f} (p95 {np.percentile(d1[q], 95):.1f}) | cast {M['c' + n].round(2)} | detail gain L* {M[n]['gain'][:, 0].round(2)}"); out[n] = o
    if "seabed" in Q.files: reef_c(Q, M)
    skin_ab(Q); GF.fit()


def reef_c(Q, M):
    p = np.load(WORK / "pair_3.npz"); x, y, v = p["x"], p["y"], p["valid"]; X, Y = TS.lab(x), TS.lab(y); sb, wa = Q["seabed"], Q["water"]; R = TS.fit_reef(X, Y, ero(sb, 5) & v, ero(wa, 5) & v); M["R"] = R
    m = TS.blur(sb.astype(np.float32), 3); o = TS.reef(R, X, guided_ch(X), m, 1., TS.big(R["res"])); o2 = TS.clarity(o, (1.4, .8, .5), 1.); o3 = TS.clarity(o, (.4, .25, .15), 1., .2); f = o * 0 + m[..., None] * o3 + (1 - m[..., None]) * o2; q = v.copy(); q[:3] = q[-3:] = False; q[:, :3] = q[:, -3:] = False
    d0, d1, d2 = deltaE2000(x, y), deltaE2000(to_rgb(o), y), deltaE2000(to_rgb(f), y); print(f"REEF C: dE00 {d0[q].mean():.2f} -> {d1[q].mean():.2f}, with clarity {d2[q].mean():.2f} | seabed {d2[q & sb].mean():.2f} water {d2[q & wa].mean():.2f}"); pickle.dump(M, open(WORK / "looks.pkl", "wb"))


def skin_ab(Q):
    for k, n, w in ((1, "A", 0.), (2, "B", 1.)):
        p = np.load(WORK / f"pair_{k}.npz"); x, y = p["x"], p["y"]; X = TS.lab(x); m = ero(Q[f"skin_{k}"], 3); o = TS.clarity(TS.skin(X, w), (.5, .3, .1), 1., .1); print(f"SKIN {n}: {m.sum()} px, dE00 {deltaE2000(x, y)[m].mean():.2f} -> {deltaE2000(to_rgb(o), y)[m].mean():.2f}")


if __name__ == "__main__": main()
