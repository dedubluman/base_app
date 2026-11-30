"""Click seeds for the classes SAM 3.1's text detector cannot find here
(selfie stick, diving mask + snorkel, hair).

The seeds are only *clicks* (positive / negative points) derived from colour
and from the SAM 3.1 body mask. The mask itself is decoded by SAM 3.1's
interactive tracker from those clicks, exactly like the repo's other tracked
parts (diver_masks_bwd.prompts_from_mask).
"""
from __future__ import annotations

import cv2
import numpy as np


def _lab_L(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * 100.0 / 255.0


def _ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _comps(m: np.ndarray, min_area: int):
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [dict(i=i, area=int(st[i, 4]), x=int(st[i, 0]), y=int(st[i, 1]), w=int(st[i, 2]),
                 h=int(st[i, 3]), cx=float(cen[i, 0]), cy=float(cen[i, 1]))
            for i in range(1, n) if st[i, 4] >= min_area], lbl


def _along(mask: np.ndarray, k: int):
    """k points spread along the principal axis of a mask, each on the mask's
    medial ridge (distance-transform maximum of its cross-section)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    c = np.stack([xs, ys], 1).astype(np.float32)
    mu = c.mean(0)
    _, _, vt = np.linalg.svd(c - mu, full_matrices=False)
    proj = (c - mu) @ vt[0]
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    pts = []
    edges = np.linspace(proj.min(), proj.max(), k + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (proj >= a) & (proj <= b)
        if sel.any():
            j = np.nonzero(sel)[0][np.argmax(dist[ys[sel], xs[sel]])]
            pts.append((float(xs[j]), float(ys[j])))
    return pts


def ring_negatives(m: np.ndarray, n: int, lo: int = 14, hi: int = 26, exclude=None):
    """n points on a ring just outside mask m (water / skin neighbours)."""
    o = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (o > lo) & (o < hi)
    if exclude is not None:
        ring &= ~exclude
    ys, xs = np.nonzero(ring)
    if len(ys) == 0:
        return []
    ang = np.arctan2(ys - ys.mean(), xs - xs.mean())
    out = []
    for a in np.linspace(-np.pi, np.pi, n, endpoint=False):
        k = np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))
        out.append((float(xs[k]), float(ys[k])))
    return out


def stick_seed(img: np.ndarray, body: np.ndarray):
    """Black selfie stick: the dark component that reaches the frame's bottom
    edge, below the grip. Returns (mask used for the clicks, pos pts, neg pts)."""
    H, W = body.shape
    L = _lab_L(img)
    dark = (L < 22).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ell(2))
    # grip region starts at the lowest part of the arm: only look below the body's
    # hand level, i.e. below the lower third of the body bbox, plus the bottom edge
    ys, xs = np.nonzero(body)
    y_hand = ys.min() + 0.55 * (ys.max() - ys.min())
    cs, lbl = _comps(dark, 1500)
    best = None
    for c in cs:
        if c["y"] + c["h"] >= H - 2 and c["h"] > 120 and c["h"] > 1.6 * c["w"] * 0.6:
            if best is None or c["area"] > best["area"]:
                best = c
    if best is None:
        return None, [], []
    m = (lbl == best["i"])
    m &= ~(cv2.dilate(body.astype(np.uint8), _ell(1)) > 0) | (np.arange(H)[:, None] > y_hand)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _ell(5)) > 0
    pos = _along(m, 5)
    neg = ring_negatives(m, 6, 16, 30)
    return m, pos, neg


def head_roi(body: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(body)
    y0, y1 = ys.min(), ys.max()
    # the head is the top part of the silhouette: width of the topmost rows
    top = body[y0:y0 + max(10, int(0.06 * (y1 - y0)))]
    tx = np.nonzero(top.any(0))[0]
    cx = (tx.min() + tx.max()) / 2 if len(tx) else xs.mean()
    wd = max(80, (tx.max() - tx.min()) if len(tx) else 140)
    roi = np.zeros_like(body)
    ya, yb = y0, int(y0 + min(0.42 * (y1 - y0), 1.9 * wd))
    xa, xb = int(cx - 1.25 * wd), int(cx + 1.25 * wd)
    roi[ya:yb, max(0, xa):xb] = True
    return roi & body


def gear_seed(img: np.ndarray, body: np.ndarray):
    """Diving mask (+ snorkel mouthpiece): the darkest blobs inside the head."""
    L = _lab_L(img)
    roi = head_roi(body)
    dark = ((L < 15) & roi).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ell(2))
    cs, lbl = _comps(dark, 250)
    if not cs:
        return None, [], []
    cs.sort(key=lambda c: -c["area"])
    keep = np.zeros(body.shape, bool)
    pos = []
    for k, c in enumerate(cs[:3]):
        if k and c["area"] < 0.12 * cs[0]["area"]:
            continue
        comp = lbl == c["i"]
        keep |= comp
        pos += _along(comp, 3 if k == 0 else 1)
    # negatives: skin/hair around the gear inside the head, plus outside water
    neg = ring_negatives(keep, 6, 16, 30)
    return keep, pos, neg


def hair_seed(img: np.ndarray, body: np.ndarray, gear: np.ndarray | None):
    """Dark, low-chroma-or-brown pixels on top of the head that are not gear."""
    roi = head_roi(body)
    ys, xs = np.nonzero(roi)
    if len(ys) == 0:
        return None, [], []
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255
    top = roi.copy()
    y_cut = ys.min() + 0.45 * (ys.max() - ys.min())
    top[np.arange(roi.shape[0]) > y_cut, :] = False
    if gear is not None:
        top &= ~(cv2.dilate(gear.astype(np.uint8), _ell(6)) > 0)
    # hair is neutral/teal-dark (b* ~ 0..2) while skin here is warm (b* ~ 8..12):
    # in this water-filtered footage warmth separates them where lightness cannot
    b = lab[..., 2] - 128.0
    cand = top & (b < 5.5) & (L < 45)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _ell(2)) > 0
    cs, lbl = _comps(cand, 300)
    if not cs:
        return None, [], []
    c = max(cs, key=lambda c: c["area"])
    m = lbl == c["i"]
    pos = _along(m, 3)
    neg = ring_negatives(m, 4, 14, 26, exclude=body & ~top)
    return m, pos, neg
