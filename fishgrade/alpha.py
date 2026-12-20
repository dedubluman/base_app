"""Mask cleanup (1008-px SAM masks) and full-resolution edge-aware soft alpha.

cleanup_lowres : keep the connected piece(s) that belong to the tracked fish, fill holes,
                 drop specks. Pieces separated from the body by a thin gap (fin / tail
                 fork) are kept when they lie within a few px of the main component.
refine_fullres : upsample the mask as a smoothed contour (no dilation), then snap its edge
                 to the real image edge with a colour guided filter, but only inside a
                 narrow uncertainty band around the SAM contour. Fully opaque core, soft
                 edge of ~2-3 px, 8-bit output. A motion-blurred tail keeps alpha < 1
                 because the guided filter follows the (soft) image gradient there.
"""
from __future__ import annotations

import cv2
import numpy as np

from fishgrade.common import W, H

SW, SH = 1008, 882
S = W / SW  # 3.8095 (same for y)


def cleanup_lowres(M: np.ndarray, prev: np.ndarray | None = None, gap_px: int = 5, speck_frac: float = 0.002) -> np.ndarray:
    M = (M > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(M, connectivity=8)
    if n <= 1:
        return M.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA].astype(float)
    if prev is not None and prev.any():
        pd = cv2.dilate(prev.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ov = np.array([(pd & (lab == k)).sum() for k in range(1, n)], float)
        main = 1 + int(np.argmax(ov * 1e6 + areas)) if ov.max() > 0 else 1 + int(np.argmax(areas))
    else:
        main = 1 + int(np.argmax(areas))
    keep = lab == main
    # satellite pieces (fin / tail tips split off by a thin gap) next to the main body
    zone = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap_px + 1,) * 2)) > 0
    for k in range(1, n):
        if k != main and areas[k - 1] >= max(6, speck_frac * areas[main - 1]) and (zone & (lab == k)).any():
            keep |= lab == k
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    # fill holes (flood the background from a padded border)
    pad = np.pad(keep.astype(np.uint8) * 255, 1)
    ff = pad.copy()
    cv2.floodFill(ff, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 255)
    holes = (ff == 0)[1:-1, 1:-1]
    return keep | holes


def roi_from_lowres(M: np.ndarray, margin_lr: int = 18):
    ys, xs = np.nonzero(M)
    lx0, lx1 = max(0, xs.min() - margin_lr), min(SW, xs.max() + 1 + margin_lr)
    ly0, ly1 = max(0, ys.min() - margin_lr), min(SH, ys.max() + 1 + margin_lr)
    return int(lx0), int(ly0), int(lx1), int(ly1)


def refine_fullres(img_rgb_f32_roi: np.ndarray, M_lr: np.ndarray, lroi, band: int = 9, radius: int = 6,
                   eps: float = 8e-4, steep: float = 2.2, ramp_px: float = 2.6):
    """img_rgb_f32_roi: float RGB 0..1 crop of the full-res frame for the full-res ROI of `lroi`.
    Returns alpha float32 in [0,1] with the same HxW as the crop."""
    lx0, ly0, lx1, ly1 = lroi
    h, w = img_rgb_f32_roi.shape[:2]
    m = M_lr[ly0:ly1, lx0:lx1].astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)                       # contour-preserving smoothing, no growth
    up = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
    prior = np.clip(up, 0, 1)
    hard = (prior > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    core = cv2.erode(hard, k) > 0
    outer = cv2.dilate(hard, k) > 0
    guide = np.ascontiguousarray(img_rgb_f32_roi[..., ::-1])   # BGR
    gf = cv2.ximgproc.guidedFilter(guide, np.clip((prior - 0.5) * 3 + 0.5, 0, 1).astype(np.float32), radius, eps)
    a = np.clip((gf - 0.5) * steep + 0.5, 0, 1)
    a = _normalise_ramp(a, target=ramp_px)
    a[core] = 1.0
    a[~outer] = 0.0
    return a.astype(np.float32)


def _smoothstep(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _normalise_ramp(a: np.ndarray, target: float = 2.6) -> np.ndarray:
    """Re-scale every sharp alpha ramp to ~`target` px (10-90 %) around the SAME 0.5 contour.
    Ramps that are genuinely wide (motion blur, w > ~8 px) are left soft."""
    sm = cv2.GaussianBlur(a, (0, 0), 0.7)
    gy, gx = np.gradient(sm)
    g = np.hypot(gx, gy)
    w = 0.8 / np.maximum(g, 1e-3)                              # px for a 10-90 % ramp (0.8 alpha range)
    wt = target + (w - target) * _smoothstep(w, 5.0, 10.0)
    k = np.where((sm > 0.15) & (sm < 0.85), w / wt, 0.0).astype(np.float32)
    k = cv2.dilate(k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    k = np.where(k > 0, np.maximum(k, 1.0), 1.0)
    return np.clip(0.5 + (a - 0.5) * k, 0, 1)


def roi_to_fullres(lroi):
    lx0, ly0, lx1, ly1 = lroi
    return (int(round(lx0 * S)), int(round(ly0 * S)), min(W, int(round(lx1 * S))), min(H, int(round(ly1 * S))))
