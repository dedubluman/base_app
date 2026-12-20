"""Step 4 base corrections: dehaze (guided-filter transmission), edge-aware clarity, S-curve.

All functions take / return float32 RGB in 0..1 (display-referred, BT.709 gamma). They work on a
full frame or on any rectangular region of it; the global parts (airlight A, transmission map)
come from a per-frame low-resolution context computed once on the whole frame (dehaze_ctx), so a
region gives the same pixels as the full frame would.
"""
from __future__ import annotations

import cv2
import numpy as np

from fishgrade.common import W, H

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
CTX_DS = 8                                       # transmission is estimated at 1/8 resolution

# tunable look parameters (the fit to the references runs AFTER these, so they set conditioning)
P = dict(
    omega=0.55,        # dehaze strength (moderate)
    t_min=0.38,
    dc_win=7,          # dark-channel window at 1/8 res (~56 px)
    clar_gain=1.9,     # detail gain of the base/detail split
    clar_r=36,
    clar_eps=3e-4,
    clar_shadow=(0.035, 0.14),   # detail gain fades out in deep shadow (do not boost noise)
    s_k=6.0,           # S-curve steepness
    s_pivot=0.38,
)


def luma(img):
    return img @ LUMA


# ----------------------------------------------------------------------------- dehaze
def dehaze_context(frame_f32: np.ndarray, alpha_full: np.ndarray | None = None, p=P):
    """Airlight A (3,) and transmission t at 1/8 res for a full frame. Underwater dark channel
    (min over G,B: red is already absorbed), fish masked out and inpainted so it cannot make a halo."""
    h8, w8 = H // CTX_DS, W // CTX_DS
    small = cv2.resize(frame_f32, (w8, h8), interpolation=cv2.INTER_AREA)
    dc = np.minimum(small[..., 1], small[..., 2])
    # airlight: brightest 0.2 % of the (windowed) dark channel
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (p["dc_win"], p["dc_win"]))
    dcw = cv2.erode(dc, k)
    thr = np.quantile(dcw, 0.998)
    A = small[dcw >= thr].mean(0)
    A = np.maximum(A, 0.05).astype(np.float32)
    norm = np.minimum(small[..., 1] / A[1], small[..., 2] / A[2])
    dcn = cv2.erode(norm, k)
    t = 1.0 - p["omega"] * np.clip(dcn, 0, 1)
    t = np.clip(t, p["t_min"], 1.0).astype(np.float32)
    if alpha_full is not None:
        a8 = cv2.resize(alpha_full.astype(np.float32), (w8, h8), interpolation=cv2.INTER_AREA)
        m = (cv2.dilate((a8 > 0.02).astype(np.uint8), np.ones((2 * p["dc_win"] + 3,) * 2, np.uint8))).astype(np.uint8)
        if m.any():
            t = cv2.inpaint((t * 255).astype(np.uint8), m * 255, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    gray = np.ascontiguousarray(luma(small))
    t = cv2.ximgproc.guidedFilter(gray, t, 10, 2e-3)       # guided-filter transmission (halo-free)
    return A, np.clip(t, p["t_min"], 1.0).astype(np.float32)


def apply_dehaze(img: np.ndarray, A: np.ndarray, t8: np.ndarray, roi, p=P):
    """roi = (x0,y0,x1,y1) of `img` within the full frame. Transmission is upsampled to the region
    with a second, full-resolution guided filter so it follows the real edges."""
    x0, y0, x1, y1 = roi
    h, w = img.shape[:2]
    # sample the 1/8 map at region coordinates (bicubic), then guided-refine at 1/2 resolution
    sx, sy = CTX_DS, CTX_DS
    mapx = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / sx - 0.5)
    mapy = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / sy - 0.5)
    t = cv2.remap(t8, np.tile(mapx, (h, 1)), np.tile(mapy[:, None], (1, w)), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    half = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    th = cv2.resize(t, (half.shape[1], half.shape[0]), interpolation=cv2.INTER_AREA)
    th = cv2.ximgproc.guidedFilter(np.ascontiguousarray(luma(half)), th, 12, 1e-3)
    t = cv2.resize(th, (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.clip(t, p["t_min"], 1.0)[..., None]
    return np.clip((img - A) / t + A, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- clarity
def _smoothstep(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def clarity(img: np.ndarray, p=P):
    """Edge-aware local contrast: guided-filter base / detail split on luma. The base keeps strong
    edges (fish against dark water), so the detail layer is ~0 right at them: no halo."""
    y = np.ascontiguousarray(luma(img))
    base = cv2.ximgproc.guidedFilter(y, y, p["clar_r"], p["clar_eps"])
    det = y - base
    g = 1.0 + (p["clar_gain"] - 1.0) * _smoothstep(base, *p["clar_shadow"])
    y2 = np.clip(base + g * det, 0, 1)
    ratio = (y2 + 1e-4) / (y + 1e-4)
    return np.clip(img * ratio[..., None], 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- S-curve
def scurve_lut(p=P, n=4096):
    x = np.linspace(0, 1, n)
    s = lambda v: 1.0 / (1.0 + np.exp(-p["s_k"] * (v - p["s_pivot"])))
    y = (s(x) - s(0.0)) / (s(1.0) - s(0.0))
    return y.astype(np.float32)


def scurve(img: np.ndarray, p=P):
    lut = scurve_lut(p)
    y = luma(img)
    y2 = np.interp(y, np.linspace(0, 1, len(lut)), lut).astype(np.float32)
    ratio = (y2 + 1e-4) / (y + 1e-4)
    return np.clip(img * ratio[..., None], 0, 1).astype(np.float32)


def base_correct(img: np.ndarray, A, t8, roi, p=P):
    """Step 4 on a region: dehaze -> clarity -> S-curve."""
    return scurve(clarity(apply_dehaze(img, A, t8, roi, p), p), p)
