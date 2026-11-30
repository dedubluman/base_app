"""Binary SAM mask -> soft, edge-aware alpha matte.

1. morphological closing with a SMALL elliptical kernel (bridges fin gaps, no bloat)
2. edge-aware guided filter, guided by the frame's luminance (He et al. 2010)
3. contrast re-centre (kills the filter's bloom skirt -> no halo) and a ~3 px
   Gaussian feather so the grade blends without a cut-out look.
Operates on an ROI around the mask for speed; returns a full-frame float32 alpha.
"""
import cv2, numpy as np

def guided_filter(I, p, r, eps):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mI, mp = box(I), box(p)
    cov = box(I * p) - mI * mp
    var = box(I * I) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return box(a) * I + box(b)

def refine_alpha(mask, bgr, close_px=5, gf_r=4, gf_eps=4e-4, feather_px=3, lo=0.3, hi=0.7, pad=48):
    H, W = mask.shape
    alpha = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return alpha
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # fill pin-holes left inside the body (spots) but never large background pockets
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 400 and not (st[i, 0] == 0 or st[i, 1] == 0):
            m[lab == i] = 1
    guide = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    guide = cv2.GaussianBlur(guide, (0, 0), 0.8)
    a = np.clip(guided_filter(guide, m.astype(np.float32), gf_r, gf_eps), 0, 1)
    a = np.clip((a - lo) / (hi - lo), 0, 1)                      # re-centre: no bloom skirt
    a = cv2.GaussianBlur(a, (0, 0), feather_px / 2.0)            # ~3 px feather
    alpha[y0:y1, x0:x1] = a
    return alpha
