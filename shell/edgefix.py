"""outline: two clean layers instead of two grades on the same mixed pixels (code from the brief of v2, unchanged)"""
import numpy as np, cv2
bl = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)
def fill(x, known, s):
    """extend the known pixels of x (float RGB) into the rest: small radius first, wider where nothing is near"""
    out = np.zeros_like(x); left = np.ones(x.shape[:2], np.float32)
    for k in (s, 2.5 * s, 7 * s):
        w = bl(known.astype(np.float32), k); v = bl(x * known[..., None].astype(np.float32), k) / np.maximum(w, 1e-4)[..., None]
        c = np.clip(w / .15, 0, 1) * left; out += v * c[..., None]; left -= c
    return out + x * left[..., None]
def recompose(shell_px, scene_px, mask, rho, scene_ok=None):
    """shell_px: picture with the shell grade on ALL pixels near the outline; scene_px: same with the rock/bed grade
    mask: hard shell mask (0/1); rho: edge blur of the RAW picture in px (sigma, 1 = sharp); scene_ok: pixels of the same surface (host rock)"""
    r = max(1.5, 1.3 * rho); inner = cv2.erode(mask, ell(r)); outer = 1 - cv2.dilate(mask, ell(r + 1))
    if scene_ok is not None: outer = outer * scene_ok
    F = np.where(inner[..., None] > 0, shell_px, fill(shell_px, inner, max(1.5, rho))); B = np.where(outer[..., None] > 0, scene_px, fill(scene_px, outer, max(1.5, rho)))
    a = bl(mask.astype(np.float32), max(.8, rho))[..., None]
    far = cv2.dilate(mask, ell(3 * r + 2))[..., None] > 0
    return np.where(far, F * a + B * (1 - a), scene_px)
