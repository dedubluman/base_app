"""Gear look (hair, dive mask, snorkel, shorts, watch, stick): one robust Lab transform per reference (diver.py's gear transform), blended with
the water's w. Pixels are taken from the SAM part masks of A and B; everything stays dark and cool-neutral.   python -m pipeline.gearfit"""
import json
import numpy as np, cv2
from .common import *
from . import tested as TS, plan as PL


def feats(l): L, a, b = (l[..., 0] - 50) / 10, (l[..., 1] + 16) / 5, (l[..., 2] + 22) / 5; return np.stack([np.ones_like(L), L, a, b, L * L], -1)


def fit_t(x, y, w, lam=2e-3, it=12):
    """robust (Huber) ridge fit of Lab -> Lab; quadratic term in L"""
    X = feats(x).astype(np.float64); n = X.shape[1]; C = np.zeros((n, 3)); R = lam * len(X) * np.eye(n); R[0, 0] = 0
    for c in range(3):
        r = np.ones(len(X))
        for _ in range(it): W = w * r; q = np.linalg.solve((X * W[:, None]).T @ X + R, (X * W[:, None]).T @ y[:, c]); r = np.minimum(1, 3.0 / np.maximum(np.abs(X @ q - y[:, c]), 1e-6))
        C[:, c] = q
    return C


def apply_t(l, C, rng):
    """inputs clamped to the fitted L range, continued with a gentle slope"""
    x = l.copy(); lo, hi = rng; x[..., 0] = np.clip(x[..., 0], lo, hi); o = feats(x) @ C.astype(np.float32); s = np.clip((C[1, 0] + 2 * C[4, 0] * (x[..., 0] - 50) / 10) / 10, .3, 1.6)
    o[..., 0] = np.clip(o[..., 0] + (l[..., 0] - x[..., 0]) * s, .5, 97); return o.astype(np.float32)


class Gear:
    def __init__(s): z = np.load(WORK / "gear_look.npz"); s.z = {k: z[k] for k in z.files}

    def __call__(s, F, w):
        """cool-neutral: chroma held to what the photos show on black gear, never warm like skin"""
        o = 0
        for v, k in ((1 - w, "A"), (w, "B")):
            if v > 0: o = o + v * apply_t(F, s.z["C" + k], s.z["r" + k])
        o[..., 1] = np.clip(o[..., 1], -7, 2.5); o[..., 2] = np.clip(o[..., 2], -9, 4.5); return o


def fit(verbose=True):
    """masks: work/fit_masks.npz with gear_1, gear_2 (1060x928 bool, eroded)"""
    Q = np.load(WORK / "fit_masks.npz"); out = {}
    for k, n in ((1, "A"), (2, "B")):
        p = np.load(WORK / f"pair_{k}.npz"); x, y = TS.lab(p["x"]), TS.lab(p["y"]); m = Q[f"gear_{k}"] & p["valid"]; X, Y = x[m], y[m]; cnt, ed = np.histogram(X[:, 0], 20); w = 1 / np.sqrt(np.maximum(cnt[np.clip(np.digitize(X[:, 0], ed) - 1, 0, 19)], 20)); w /= w.mean()
        C = fit_t(X, Y, w); r = np.percentile(X[:, 0], [.5, 99]); out["C" + n], out["r" + n] = C, r; P = apply_t(X, C, r); e = deltaE2000(np.clip(cv2.cvtColor(P[None], cv2.COLOR_Lab2RGB), 0, 1), p["y"][m][None])
        if verbose: print(f"gear {n}: {m.sum()} px, dE00 {e.mean():.2f}, source L* {r.round(1)}, L* map", {v: round(float(np.median(P[np.abs(X[:, 0] - v) < 2, 0])), 1) for v in (5, 12, 25, 35) if (np.abs(X[:, 0] - v) < 2).sum() > 20}, "median a,b", np.median(P[:, 1:], 0).round(1), "photo", np.median(Y[:, 1:], 0).round(1))
    np.savez(WORK / "gear_look.npz", **out)


if __name__ == "__main__": fit()
