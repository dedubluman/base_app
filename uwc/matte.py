"""Mask -> soft alpha refinement and flow-compensated temporal stabilisation."""
from __future__ import annotations
import cv2, numpy as np
from .grade import guided

_K = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def soft_alpha(mask, guide_gray, r=3, eps=2e-4, band=5, snap=1.6):
    """Binary SAM mask -> alpha whose edge follows the image edge (guided filter) but is confined to a
    narrow band around the SAM boundary: outside the band the SAM decision is kept exactly."""
    m = mask.astype(np.float32)
    if not mask.any():
        return m
    a = guided(guide_gray, m, r, eps)
    a = np.clip((a - 0.5) * snap + 0.5, 0, 1)
    m8 = mask.astype(np.uint8)
    near = (cv2.dilate(m8, _K(2 * band + 1)) > 0) & ~(cv2.erode(m8, _K(2 * band + 1)) > 0)
    return np.where(near, a, m).astype(np.float32)


def temporal_stabilise(alpha, prev_alpha_warped, trust, beta=0.35):
    """Blend the current alpha with the previous (flow-warped) alpha where the flow was reliable
    (trust in 0..1). Flow compensation means there is no lag on moving edges."""
    b = beta * trust
    return alpha * (1 - b) + prev_alpha_warped * b
