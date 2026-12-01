"""Edge refinement of the stabilised mattes (applied per frame at render time).

Alphas are rebuilt from the 0.5 level set of the stabilised matte through a *signed distance
field*, so the edge position is a smooth function of the (temporally stable) mask rather than
of per-frame pixel noise. Widths scale with resolution and with object size.
"""
from __future__ import annotations
import cv2
import numpy as np


def _sdf(binary):
    """Signed distance in px: >0 inside, <0 outside."""
    b = binary.astype(np.uint8)
    return cv2.distanceTransform(b, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _lab_chroma(rgb):
    lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    return lab, np.hypot(lab[..., 1], lab[..., 2])


def refine_starfish(alpha, rgb, p=None):
    """Contract ~1 px, feather ~2.5 px and drop sand-coloured fringe pixels (no pink rim)."""
    p = {"contract": 0.012, "feather": 0.011, "guard": True, **(p or {})}
    b = alpha > 0.5
    if b.sum() < 30:
        return alpha * 0
    h, w = alpha.shape
    res = w / 1080.0
    sc = float(np.sqrt(b.sum()))
    r = float(np.clip(p["contract"] * sc, 0.6, 1.8)) * res           # px the edge moves inwards
    f = float(np.clip(p["feather"] * sc, 0.7, 1.6)) * res            # half feather width
    sd = _sdf(b)
    a = _smoothstep((sd - (r - f)) / (2 * f))
    if p["guard"]:
        lab, c = _lab_chroma(rgb)
        inner = sd > 3.0 * res
        if inner.sum() > 10:
            c_in = float(np.median(c[inner]))
            lo, hi = 0.40 * c_in, 0.70 * c_in
            band = np.abs(sd) < 4.5 * res
            # fringe pixels that are not saturated like the animal (sand / shadow) lose alpha
            guard = _smoothstep((cv2.GaussianBlur(c, (0, 0), 0.7) - lo) / max(hi - lo, 1e-3))
            a = np.where(band, a * np.maximum(guard, _smoothstep((sd - 2.5 * res) / (1.5 * res))), a)
    return a.astype(np.float32)


def refine_artifact(alpha, rgb, p=None):
    """Smooth the contour (closes notches / jaggies), grow it ~1 px so no edge bits are missed,
    and blend over a wide soft edge into rock and seabed."""
    p = {"smooth": 2.2, "grow": 1.0, "feather": 2.6, **(p or {})}
    b = alpha > 0.5
    if b.sum() < 100:
        return alpha * 0
    h, w = alpha.shape
    res = w / 1080.0
    sd = _sdf(b)
    sd = cv2.GaussianBlur(sd, (0, 0), p["smooth"] * res)             # smooth the *contour*, not the mask
    f = p["feather"] * res
    a = _smoothstep((sd + p["grow"] * res + f) / (2 * f))
    return a.astype(np.float32)


def shadow_weight(rgb, alpha, lo=0.40, hi=0.75):
    """0..1 weight that fades the warm regional grade out where the *source* inside the matte is
    very dark (shadow under the overhang): those pixels keep the deep teal global grade instead
    of turning into noisy burnt-brown."""
    lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 2.5)
    m = alpha > 0.5
    if m.sum() < 50:
        return np.ones_like(alpha)
    Lm = float(np.median(lab[..., 0][m]))
    return _smoothstep((L - lo * Lm) / ((hi - lo) * Lm)).astype(np.float32)
