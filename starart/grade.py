"""Cinematic grade derived from the (ungraded frame, graded reference) pair.

Global look  = cubic RGB polynomial (colour/tone) x smooth luminance gain field
               (vignette + soft pools of light that follow the subjects).
Regional looks = starfish -> natural vibrant pink, artifact -> bronze/ochre gold
                 with extra local contrast, both inside feathered SAM mattes.
All maths in float32 gamma-encoded RGB 0..1.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np

# ----------------------------------------------------------------- helpers
def feats(x: np.ndarray) -> np.ndarray:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return np.stack([np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, r * b, g * b,
                     r ** 3, g ** 3, b ** 3], 1)


def luma(x):
    return x @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def gain_basis(shape, star_a, art_a):
    """Basis maps for the log-gain field. star_a/art_a are 0..1 mattes (H,W)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w - 0.5, yy / h - 0.5
    r2 = (2 * u) ** 2 + (2 * v) ** 2
    return [np.ones_like(u), r2, _pool(star_a, 0.16 * w), _pool(art_a, 0.20 * w), u, v]


def _pool(m, sigma):
    """Soft pool of light: heavily blurred matte, normalised to peak 1."""
    g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    return g / max(float(g.max()), 1e-6) if g.max() > 0 else g


def fit_global(src, ref, bg, star_a, art_a, iters=6, ridge=1e-3):
    """src/ref float RGB (same size). Returns dict of params."""
    S = 3.0
    sb, rb = cv2.GaussianBlur(src, (0, 0), S), cv2.GaussianBlur(ref, (0, 0), S)
    B = gain_basis(src.shape[:2], star_a, art_a)
    idx = np.flatnonzero(bg.ravel())[::5]
    Bm = np.stack([b.ravel()[idx] for b in B], 1)
    X = feats(sb.reshape(-1, 3)[idx]); Y = rb.reshape(-1, 3)[idx]
    c = np.zeros(len(B))
    for it in range(iters):
        gain = np.exp(Bm @ c)[:, None]
        Wt = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ (Y / gain))
        P = np.clip(X @ Wt, 0.02, 1)
        t = np.log((luma(Y) + 0.02) / (luma(P) + 0.02))
        c = np.linalg.solve(Bm.T @ Bm + 1e-2 * np.eye(len(B)), Bm.T @ t)
        c[0] = np.clip(c[0], -0.5, 0.5)
    gain = np.exp(Bm @ c)[:, None]
    err = np.abs(np.clip(X @ Wt, 0, 1) * gain - Y).mean()
    return {"poly": Wt.tolist(), "gain_coef": c.tolist(), "fit_err_blurred": float(err)}


def apply_global(rgb, params, star_a, art_a, gain_strength=1.0):
    h, w = rgb.shape[:2]
    Wt = np.array(params["poly"], np.float32)
    out = np.clip(feats(np.clip(rgb, 0, 1).reshape(-1, 3)) @ Wt, 0, 1).reshape(h, w, 3)
    c = np.array(params["gain_coef"], np.float32)
    B = gain_basis((h, w), star_a, art_a)
    lg = sum(ci * bi for ci, bi in zip(c, B)) * gain_strength
    return out * np.clip(np.exp(lg), 0.35, 2.0)[..., None]
