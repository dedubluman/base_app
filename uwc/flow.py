"""Optical-flow helpers: dense DIS flow, forward/backward consistency, mask warping."""
from __future__ import annotations
import cv2, numpy as np

_dis = None

def _get_dis():
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _dis.setUseSpatialPropagation(True)
    return _dis

def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

def flow(a_bgr, b_bgr, scale=0.5):
    """Dense flow a -> b in a's pixel grid (px units at full res)."""
    ga, gb = gray(a_bgr), gray(b_bgr)
    if scale != 1.0:
        ga = cv2.resize(ga, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    f = _get_dis().calc(ga, gb, None)
    if scale != 1.0:
        f = cv2.resize(f, (a_bgr.shape[1], a_bgr.shape[0]), interpolation=cv2.INTER_LINEAR) / scale
    return f.astype(np.float32)

def warp_back(img, f):
    """Sample `img` (frame B) at x + f(x): returns B warped into A's grid (f is A->B)."""
    h, w = f.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)

def fb_consistency(f_ab, f_ba):
    """Forward-backward flow error (px) in A's grid."""
    back = warp_back(f_ba, f_ab)
    return np.linalg.norm(f_ab + back, axis=-1)

def iou(a, b):
    a = a > 0.5; b = b > 0.5
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0

def boundary_dist(a, b):
    """Symmetric mean boundary distance (px) between two binary masks (cheap Chamfer)."""
    a8 = (a > 0.5).astype(np.uint8); b8 = (b > 0.5).astype(np.uint8)
    if not a8.any() or not b8.any():
        return 0.0 if (not a8.any() and not b8.any()) else 99.0
    ea = a8 - cv2.erode(a8, np.ones((3, 3), np.uint8)); eb = b8 - cv2.erode(b8, np.ones((3, 3), np.uint8))
    da = cv2.distanceTransform(1 - ea, cv2.DIST_L2, 3); db = cv2.distanceTransform(1 - eb, cv2.DIST_L2, 3)
    return float(0.5 * (db[ea > 0].mean() + da[eb > 0].mean()))
