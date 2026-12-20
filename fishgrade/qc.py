"""Numeric mask QC (no looking at images).

Per frame: IoU with the previous frame (raw and centroid-aligned), area change %, centroid jump,
bbox-length deficit vs. neighbouring frames (cut-off tail/fin tips), colour-evidence under-coverage
(fish-coloured pixels just outside the alpha that touch it) and soft-edge width. The post-grade spill
score lives in spill_score().
"""
from __future__ import annotations

import cv2
import numpy as np

# ---- thresholds (the first four are the user's)
IOU_MIN = 0.85
AREA_CHG_MAX = 15.0          # percent
UNDER_COV_BLOB_MAX = 300     # px: largest fish-coloured blob touching the alpha from outside
LEN_DEFICIT_MAX = 6.0        # percent shorter than the median of the neighbouring frames
CENTROID_MAX_FRAC = 0.35     # centroid jump / fish length
EDGE_W_MAX = 3.0             # px, 10-90 % alpha transition (sharp parts)
SPILL_MAX = 2.0              # Lab chroma units


def _lab(rgb_f32):
    return cv2.cvtColor(np.ascontiguousarray(rgb_f32), cv2.COLOR_RGB2LAB)


def _ell(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def mask_stats(alpha: np.ndarray):
    """alpha: float 0..1 (ROI or full). Returns area, centroid (x,y), bbox, major length."""
    m = alpha > 0.5
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return dict(area=0, cx=0.0, cy=0.0, bbox=(0, 0, 0, 0), length=0.0)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts[:: max(1, len(pts) // 20000)] - c, full_matrices=False)
    proj = (pts - c) @ vt[0]
    return dict(area=int(m.sum()), cx=float(c[0]), cy=float(c[1]),
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                length=float(proj.max() - proj.min()))


def under_coverage(rgb_roi: np.ndarray, alpha_roi: np.ndarray, near: int = 45, far0: int = 47, far1: int = 70, return_blob: bool = False):
    """Fish-coloured pixels in a band outside the alpha that touch it. Returns (per-contour ratio,
    largest touching blob in px, total px). A missed fin / tail tip shows up as a sizeable blob."""
    cv2.setRNGSeed(12345)                                  # k-means init: make the QC deterministic
    inside = alpha_roi > 0.5
    if inside.sum() < 200:
        return (0.0, 0, 0, np.zeros(inside.shape, bool)) if return_blob else (0.0, 0, 0)
    lab = _lab(rgb_roi)
    core = cv2.erode(inside.astype(np.uint8), _ell(5)) > 0
    if core.sum() < 100:
        core = inside
    d_in = inside.astype(np.uint8)
    ring_near = (cv2.dilate(d_in, _ell(near)) > 0) & (cv2.dilate(d_in, _ell(2)) == 0)
    ring_far = (cv2.dilate(d_in, _ell(far1)) > 0) & (cv2.dilate(d_in, _ell(far0)) == 0)
    if ring_far.sum() < 500 or ring_near.sum() < 50:
        return (0.0, 0, 0, np.zeros(inside.shape, bool)) if return_blob else (0.0, 0, 0)

    def protos(px, k):
        px = px[:: max(1, len(px) // 6000)].astype(np.float32)
        k = min(k, max(1, len(px) // 50))
        _, lab_, cen = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        out = []
        for j in range(k):
            sel = px[lab_.ravel() == j]
            if len(sel) < 10:
                continue
            cov = np.cov(sel.T) + np.eye(3) * 4.0
            out.append((sel.mean(0), np.linalg.inv(cov)))
        return out

    fp, bp = protos(lab[core], 4), protos(lab[ring_far], 4)

    def dist(protos_, px):
        d = np.full(len(px), 1e9, np.float32)
        for mu, ic in protos_:
            v = px - mu
            d = np.minimum(d, np.sqrt(np.einsum("ij,jk,ik->i", v, ic, v)))
        return d

    ys, xs = np.nonzero(ring_near)
    px = lab[ys, xs]
    df, db = dist(fp, px), dist(bp, px)
    like = np.zeros(inside.shape, np.uint8)
    sel = (df < db - 0.75) & (df < 3.0)
    like[ys[sel], xs[sel]] = 1
    like = cv2.morphologyEx(like, cv2.MORPH_OPEN, _ell(1))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(like, connectivity=8)
    touch = cv2.dilate(d_in, _ell(3)) > 0
    cnt, big, kbig = 0, 0, 0
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= 25 and (touch & (lab_cc == k)).any():
            cnt += int(st[k, cv2.CC_STAT_AREA])
            if st[k, cv2.CC_STAT_AREA] > big:
                big, kbig = int(st[k, cv2.CC_STAT_AREA]), k
    contour = max(1.0, float((d_in - cv2.erode(d_in, _ell(1))).sum()))
    if return_blob:
        return cnt / contour, big, cnt, ((lab_cc == kbig) if kbig else np.zeros(inside.shape, bool))
    return cnt / contour, big, cnt


def edge_width(alpha_roi: np.ndarray):
    """Mean 10-90 % transition width (px) = area of 0.1<a<0.9 per px of contour."""
    a = alpha_roi
    soft = ((a > 0.1) & (a < 0.9)).sum()
    inside = (a > 0.5).astype(np.uint8)
    contour = max(1.0, float((inside - cv2.erode(inside, _ell(1))).sum()))
    return float(soft) / contour


def spill_score(graded_rgb_roi: np.ndarray, alpha_roi: np.ndarray):
    """After recolour: warm hue/chroma in a 6 px ring just outside the alpha vs the surrounding background."""
    a = (alpha_roi > 0.02).astype(np.uint8)
    lab = _lab(graded_rgb_roi)
    A, B = lab[..., 1], lab[..., 2]          # float32 Lab: a, b are signed (no +128 offset)
    chroma = np.hypot(A, B)
    hue = np.degrees(np.arctan2(B, A)) % 360
    warm = np.where((hue > 15) & (hue < 110) & (chroma > 8), chroma, 0.0)
    ring = (cv2.dilate(a, _ell(6)) > 0) & (a == 0)
    far = (cv2.dilate(a, _ell(40)) > 0) & (cv2.dilate(a, _ell(14)) == 0)
    if ring.sum() < 20 or far.sum() < 100:
        return 0.0
    return float(warm[ring].mean() - warm[far].mean())


def _moments(m):
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    u, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]
    t = (pts - c) @ ax
    # head/tail sign: the side with the larger extent from the centroid breaks the 180 deg ambiguity
    if abs(t.max()) < abs(t.min()):
        ax = -ax
    return c, len(xs), float(np.arctan2(ax[1], ax[0]))


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def motion_compensated_iou(prev_m, cur_m, prev_gray=None, cur_gray=None):
    """IoU of `cur_m` with `prev_m` after compensating the object's motion.
    sim : similarity (translation + scale + in-plane rotation) from the mask moments
    flow: DIS optical flow warp of the previous mask (non-rigid), if gray images are given
    returns (raw, sim, flow, best)"""
    raw = _iou(prev_m, cur_m)
    if not prev_m.any() or not cur_m.any():
        return raw, 0.0, 0.0, 0.0
    c0, a0, t0 = _moments(prev_m)
    c1, a1, t1 = _moments(cur_m)
    s = np.sqrt(a1 / a0)
    dth = np.degrees(t1 - t0)
    R = cv2.getRotationMatrix2D((float(c0[0]), float(c0[1])), -dth, float(s))
    R[:, 2] += c1 - c0
    sim_m = cv2.warpAffine(prev_m.astype(np.uint8), R, (prev_m.shape[1], prev_m.shape[0]), flags=cv2.INTER_NEAREST) > 0
    sim = _iou(sim_m, cur_m)
    fl = 0.0
    if prev_gray is not None:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(cur_gray, prev_gray, None)             # cur(x) ~ prev(x + flow)
        h, w = cur_m.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        warped = cv2.remap(prev_m.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR) > 0.5
        fl = _iou(warped, cur_m)
    return raw, sim, fl, max(sim, fl)


def length_deficit(lens: dict, i: int, half: int = 3):
    """Percent by which frame i's fish length falls short of the linear trend of its neighbours."""
    ks = [k for k in range(i - half, i + half + 1) if k != i and k in lens]
    if len(ks) < 2:
        return 0.0
    x = np.array(ks, float)
    y = np.array([lens[k] for k in ks], float)
    A = np.stack([x, np.ones_like(x)], 1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = coef[0] * i + coef[1]
    return float((pred - lens[i]) / max(pred, 1.0) * 100)
