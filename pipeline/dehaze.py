"""Underwater-aware dehaze (UDCP / red-channel-prior flavour).

Per frame (at 1/8 res): veiling light A (per-channel, from the haziest open-water pixels of the
G/B dark channel) and a dark-channel ratio map D = minfilter(min(G/A_g, B/A_b)). The diver (SAM mask)
is excluded from D and filled from the surrounding water. A and D are smoothed over time
(Gaussian over frames) so there is no flicker. Transmission t = clip(1 - omega*D, t0, 1) is applied at
render time, so the strength omega can be tuned without re-estimating.
    J = (I - A) / t + A
"""
import numpy as np, cv2
from .common import *

SMALL_W = 480
PATCH = 11
T0 = 0.30


def to_small(rgb, w=SMALL_W):
    h = int(round(rgb.shape[0] * w / rgb.shape[1]))
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def estimate_one(rgb_s, diver_s=None):
    """rgb_s: small float32 RGB; diver_s: small bool/float mask (1 = diver) or None."""
    valid = np.ones(rgb_s.shape[:2], np.float32) if diver_s is None else (1 - cv2.dilate(diver_s.astype(np.uint8), np.ones((7, 7), np.uint8))).astype(np.float32)
    gb = np.minimum(rgb_s[..., 1], rgb_s[..., 2])
    k = np.ones((PATCH, PATCH), np.uint8)
    dark = cv2.erode(gb, k)
    # veiling light: haziest = largest dark channel among valid pixels (top 0.3%), then brightest of those
    dv = np.where(valid > 0, dark, -1)
    thr = np.quantile(dv[valid > 0], 0.997)
    m = (dv >= thr) & (valid > 0)
    A = rgb_s[m].mean(0)
    ratio = np.minimum(rgb_s[..., 1] / A[1], rgb_s[..., 2] / A[2])
    D = cv2.erode(ratio, k)
    D = np.clip(D, 0, 1)
    # fill diver region from surroundings (normalised convolution)
    num = cv2.GaussianBlur(D * valid, (0, 0), 14); den = cv2.GaussianBlur(valid, (0, 0), 14)
    D = np.where(valid > 0, D, num / np.maximum(den, 1e-3))
    D = guided_filter(luma(rgb_s).astype(np.float32), D.astype(np.float32), 10, 1e-3)
    return A.astype(np.float32), np.clip(D, 0, 1).astype(np.float32)


def smooth_time(arr, sigma):
    """arr: (T, ...) Gaussian smoothing along axis 0 with edge replication."""
    T = arr.shape[0]
    rad = int(3 * sigma) + 1
    ks = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2); ks /= ks.sum()
    pad = np.concatenate([np.repeat(arr[:1], rad, 0), arr, np.repeat(arr[-1:], rad, 0)], 0)
    out = np.zeros_like(arr, dtype=np.float32)
    for i, k in enumerate(ks):
        out += k * pad[i:i + T]
    return out


def sample_map(m, shape, roi=None, full_hw=None):
    """small whole-frame map -> full-res (or the ROI (x0,y0,x1,y1) of it) by bilinear sampling at pixel centres"""
    if roi is None:
        return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    Hf, Wf = full_hw
    x0, y0, x1, y1 = roi
    sx = (np.arange(x0, x1, dtype=np.float32) + 0.5) * (m.shape[1] / Wf) - 0.5
    sy = (np.arange(y0, y1, dtype=np.float32) + 0.5) * (m.shape[0] / Hf) - 0.5
    mx, my = np.meshgrid(sx, sy)
    return cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply(rgb, A, D, omega, roi=None, full_hw=None):
    """rgb: full-res float32 frame, or the ROI (x0,y0,x1,y1) of it; A (3,), D small map (whole frame)."""
    t = sample_map(np.clip(1.0 - omega * D, T0, 1.0), rgb.shape[:2], roi, full_hw)[..., None]
    J = (rgb - A[None, None, :]) / t + A[None, None, :]
    return np.clip(J, 0, 1).astype(np.float32)
