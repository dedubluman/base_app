"""Per-frame masked cinematic grade (float32, display-referred BT.709 RGB 0..1).

    out = clarity( Gw(x)(1-a_skin-a_gear) + Gs(x) a_skin + Gg(x) a_gear )

Gw / Gs / Gg are 33^3 LUTs (water, skin, gear) fitted to the reference images and
blended in time between the three scene looks (B backlit surface -> A seabed ->
C overhead) with fixed smooth weights -- never per-frame auto-grading.
"""
from __future__ import annotations
import cv2, numpy as np
from .colormodel import apply_lut

LOOKS = ("B", "A", "C")


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def look_weights(t, knots):
    """knots: dict with b_end, a_start, a_end, c_start (frame numbers). B holds until b_end, eases
    into A by a_start, holds A until a_end, eases into C by c_start."""
    wb = 1.0 - smoothstep((t - knots["b_end"]) / max(1e-6, knots["a_start"] - knots["b_end"]))
    wc = smoothstep((t - knots["a_end"]) / max(1e-6, knots["c_start"] - knots["a_end"]))
    wa = max(0.0, 1.0 - wb - wc)
    s = wb + wa + wc
    return {"B": wb / s, "A": wa / s, "C": wc / s}


def blend_luts(luts, cls, w):
    out = None
    for k in LOOKS:
        if w[k] <= 1e-6:
            continue
        key = f"{k}_{cls}"
        t = luts[key] * w[k]
        out = t if out is None else out + t
    return out


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)


def guided(I, p, r, eps):
    """Gray-guide guided filter (He et al.), float32 HxW."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def clarity(rgb, amount_map, r=14, eps=0.012 ** 2):
    """Edge-preserving local-contrast boost on luminance only (detail = L - guided base)."""
    L = luma(rgb).astype(np.float32)
    base = guided(L, L, r, eps)
    detail = L - base
    return rgb + (amount_map * detail)[..., None]


def dither(rgb, rng, amp=1.0 / 255.0):
    """TPDF dither at 1 LSB (8-bit) so smooth navy gradients do not band after quantisation."""
    n = (rng.random(rgb.shape, dtype=np.float32) - rng.random(rgb.shape, dtype=np.float32)) * amp
    return rgb + n


def deblock(rgb, r=10, eps=0.0125 ** 2):
    """Pre-grade clean-up of the H.264 source: a luma-guided filter flattens regions whose variation is below
    ~3 code values (macroblock steps, 8-bit quantisation) and leaves real texture and edges alone. Without it
    the steep tone curve of the grade magnifies the block pattern in smooth water."""
    L = luma(rgb).astype(np.float32)
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = guided(L, rgb[..., c].astype(np.float32), r, eps)
    return out


def clarity_layers(rgb, layers, r=40, eps=0.15 ** 2):
    """Mask-aware local contrast. Each layer (alpha, amount) is smoothed ONLY from its own pixels (normalised
    convolution), so bright skin never leaks into the water's local average and vice versa -- that leak is
    what draws halos around a subject when a plain local-contrast filter is used."""
    L = luma(rgb).astype(np.float32)
    total = np.zeros_like(L)
    for a, k in layers:
        if not np.any(np.asarray(k) > 0):
            continue
        a = a.astype(np.float32)
        num = guided(L, L * a, r, eps)
        den = guided(L, a, r, eps)
        base = num / np.maximum(den, 2e-2)
        total += k * (L - base) * a
    return rgb + total[..., None]
