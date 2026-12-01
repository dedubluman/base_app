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
    """Colour-guarded soft edge (no light rim).

    The tracked matte is only a *geometric* hint. The edge is rebuilt from its signed distance with a
    subtle ~2.5 px feather, then multiplied by a saturation guard in a narrow band around the
    contour: pixels that are starfish-coloured keep the pink grade even if SAM cut a pixel too
    tight (so no orange/white fringe is left behind), pixels that are sand / shadow lose it even if
    SAM cut a pixel too wide (so no pink halo on the seabed)."""
    p = {"grow": 1.8, "feather": 0.011, **(p or {})}
    b = alpha > 0.5
    if b.sum() < 30:
        return alpha * 0
    h, w = alpha.shape
    res = w / 1080.0
    sc = float(np.sqrt(b.sum()))
    f = float(np.clip(p["feather"] * sc, 0.7, 1.6)) * res            # half feather width
    grow = float(np.clip(0.02 * sc, 0.8, p["grow"])) * res           # let the guard reach fringe pixels
    sd = _sdf(b)
    geom = _smoothstep((sd + grow - 0.0 + f) / (2 * f))
    lab, c = _lab_chroma(rgb)
    c = cv2.GaussianBlur(c, (0, 0), 0.8 * res)
    inner = sd > 3.0 * res
    if inner.sum() < 10:
        return geom.astype(np.float32)
    c_in = float(np.median(c[inner]))
    lo, hi = 0.42 * c_in, 0.72 * c_in
    guard = _smoothstep((c - lo) / max(hi - lo, 1e-3))
    deep = _smoothstep((sd - 2.0 * res) / (1.5 * res))               # well inside: always starfish
    a = geom * np.maximum(guard, deep)
    # outside the geometric reach nothing may be painted
    a = np.where(sd < -(grow + 2 * f + 1.0 * res), 0.0, a)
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


def _norm_blur(img, w, sigma):
    """Normalised convolution: weighted local average of img (H,W,3) using weights w (H,W)."""
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    return num / np.maximum(den, 1e-4), den[..., 0]


def starfish_edge_pass(comp, star_graded, star_a):
    """Kill edge rims on a composite.
    comp         : frame after the global grade (starfish not yet composited), float RGB
    star_graded  : fully graded starfish colours
    star_a       : refined starfish alpha
    Returns the final composite. Inner rim (<=2.5 px) takes the body's own pink (normalised
    convolution of the deep interior), the outer ring (<=4.5 px outside) takes the surrounding
    seabed colour, so neither the lightened source edge pixels nor the cut leave an outline."""
    h, w = star_a.shape
    res = w / 1080.0
    b = star_a > 0.5
    if b.sum() < 30:
        return comp
    sd = _sdf(b)
    # --- inner rim: pull the colour from deeper inside the animal
    deep = (sd > 3.2 * res).astype(np.float32)
    body, den = _norm_blur(star_graded, deep, 2.5 * res)
    w_in = _smoothstep((3.2 * res - sd) / (3.2 * res)) * (den > 0.02)
    sg = star_graded * (1 - 0.9 * w_in[..., None]) + body * 0.9 * w_in[..., None]
    out = comp * (1 - star_a[..., None]) + sg * star_a[..., None]
    # --- outer ring: replace lightened fringe pixels by the local seabed colour
    far = (_smoothstep((-sd - 3.5 * res) / (1.5 * res))).astype(np.float32)
    bgc, den2 = _norm_blur(comp, far, 2.0 * res)
    hp = np.clip(comp - cv2.GaussianBlur(comp, (0, 0), 1.6 * res), -0.05, 0.05)   # keep seabed grain in the fill
    ring = _smoothstep((-sd + 0.6 * res) / (1.0 * res)) * (1 - _smoothstep((-sd - 3.0 * res) / (1.5 * res)))
    ring = ring * (den2 > 0.02) * (1 - star_a) * 0.85
    out = out * (1 - ring[..., None]) + (bgc + 0.8 * hp) * ring[..., None]
    return out
