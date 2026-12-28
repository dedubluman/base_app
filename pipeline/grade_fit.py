"""Fit the global colour transform (dehazed ungraded -> graded) on the two reference pairs.
   x = area-resized dehazed anchor (1060x927), y = graded reference / V(r)."""
import json, sys
import numpy as np, cv2
from .common import *
from . import dehaze as DZ
from .lut_fit import *

RW, RH = 1060, 927


def load_ref(k):
    g = cv2.imread(str(REPO / f"input/ref_graded_{k}.jpg"))[:, :, ::-1].astype(np.float32) / 255
    u = cv2.imread(str(REPO / f"input/ref_ungraded_{k}.jpg"))[:, :, ::-1].astype(np.float32) / 255
    return g, u


def anchor_frame(k, den_dir=None):
    idx = ANCHORS[k]
    p = (den_dir or DEN16) / f"{idx:04d}.png"
    return load16(p)


def exclusion_mask(x, y):
    """pixels to leave out of the fit: particles/specks and strong edges (possible misregistration)."""
    sp_ = speck_mask(x, 0.03, 3) | speck_mask(y, 0.03, 3)
    gx = lambda a: np.hypot(cv2.Sobel(luma(a), cv2.CV_32F, 1, 0), cv2.Sobel(luma(a), cv2.CV_32F, 0, 1))
    gxx, gyy = gx(cv2.GaussianBlur(x, (0, 0), 1)), gx(cv2.GaussianBlur(y, (0, 0), 1))
    ed = (gxx > np.percentile(gxx, 94)) | (gyy > np.percentile(gyy, 94))
    bad = cv2.dilate((sp_ | ed).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return bad


def prepare(omega, dz_params, den_dir=None):
    """dz_params: {k: (A, D)}. Returns dict k -> (x_dehazed_small, y_graded, bad)."""
    out = {}
    for k in (1, 2):
        full = anchor_frame(k, den_dir)
        A, D = dz_params[k]
        dh = DZ.apply(full, A, D, omega)
        x = cv2.resize(dh, (RW, RH), interpolation=cv2.INTER_AREA)
        y, _ = load_ref(k)
        out[k] = (x, y, exclusion_mask(x, y))
    return out


def fit_with_vignette(data, lam_s=3e-2, lam_r=1e-3, iters=3, nsamp=250000, seed=0, use=(1, 2)):
    rng = np.random.default_rng(seed)
    r = radius_map(RH, RW)
    V = Vignette()
    lut = None
    for it in range(iters):
        X, Y, R = [], [], []
        for k in use:
            x, y, bad = data[k]
            v = V.gain(r)[..., None]
            ok = ~bad & (v[..., 0] > 0.08)
            idx = np.flatnonzero(ok.ravel())
            sel = rng.choice(idx, size=min(nsamp // len(use), len(idx)), replace=False)
            X.append(x.reshape(-1, 3)[sel]); Y.append((y / np.maximum(v, 0.08)).reshape(-1, 3)[sel]); R.append(r.ravel()[sel])
        X = np.concatenate(X); Y = np.clip(np.concatenate(Y), 0, 1.0)
        lut = fit_lut(X, Y, balance_weights(X), lam_s, lam_r)
        # update vignette from all valid pixels using current LUT prediction
        pr, tg, rr, vv = [], [], [], []
        for k in use:
            x, y, bad = data[k]
            P = apply_lut(x, lut)
            ok = ~bad
            pr.append(luma(P)[ok]); tg.append(luma(y)[ok]); rr.append(r[ok])
        V.fit_step(np.concatenate(pr), np.concatenate(tg), np.concatenate(rr), np.ones(sum(len(a) for a in pr), bool))
    return lut, V


def evaluate(data, lut, V, use=(1, 2)):
    r = radius_map(RH, RW)
    res = {}
    for k in use:
        x, y, bad = data[k]
        P = np.clip(apply_lut(x, lut) * V.gain(r)[..., None], 0, 1)
        de = deltaE2000(P, y)
        res[k] = float(de[~bad].mean())
    return res
