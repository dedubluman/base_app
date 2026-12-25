"""One virtual camera: (1) background similarity tracking (diver masked out), (2) smoothed 'intended' camera
path -> per-frame stabilising warp B_f (near identity), (3) L1-optimal 9:16 crop path (cx, cy, hc) in the
stabilised space that follows the diver (torso-centred), with margin + zoom-velocity constraints,
(4) one composite affine per frame (output px -> source px) resampled once."""
import json
import numpy as np, cv2
from scipy.optimize import linprog
from scipy.signal import savgol_filter
import scipy.sparse as sp
from .common import *

OUT_W, OUT_H = 1080, 1920
ASPECT = OUT_W / OUT_H           # 0.5625
MARGIN = 0.07                    # total stabilisation margin (fraction of frame size; half per side)
UPSCALE_MAX = 1.35              # allowed Lanczos up-scale of the far, small diver (then the usual final sharpen)
HC_MIN = 1920.0 / UPSCALE_MAX   # min crop height in source px (1422 -> 1.35x up-scale to 1080x1920)
HC_MAX = FULL_H * (1 - MARGIN)   # max crop height keeping the margin (3125 px -> 1758x3125)


# ---------------------------------------------------------------- 1. global motion
def track_background(gray_small, diver_masks_small, scale=2.0):
    """gray_small: list of uint8 (half-res) frames; diver_masks_small: list of bool (same size).
    Returns list of 2x3 similarity T_f (frame f coords -> frame f-1 coords) in FULL-res px, and inlier ratios."""
    T = [np.array([[1, 0, 0], [0, 1, 0]], np.float64)]
    inl = [1.0]
    lk = dict(winSize=(41, 41), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for f in range(1, len(gray_small)):
        prev, cur = gray_small[f - 1], gray_small[f]
        m = (~cv2.dilate((diver_masks_small[f - 1] | diver_masks_small[f]).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)).astype(np.uint8) * 255
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=1500, qualityLevel=0.003, minDistance=12, mask=m, blockSize=7)
        if pts is None or len(pts) < 20:
            T.append(T[-1].copy()); inl.append(0.0); continue
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **lk)
        good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(back - pts, axis=2)[:, 0] < 0.8)
        p0, p1 = pts[good][:, 0], nxt[good][:, 0]
        if len(p0) < 12:
            T.append(T[-1].copy()); inl.append(0.0); continue
        M, inliers = cv2.estimateAffinePartial2D(p1, p0, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000, confidence=0.995)
        if M is None:
            T.append(T[-1].copy()); inl.append(0.0); continue
        M = M.astype(np.float64)
        M[:, 2] *= scale            # translation to full-res px (linear part is scale-free)
        T.append(M); inl.append(float(inliers.mean()))
    return T, inl


def to3(M):
    A = np.eye(3); A[:2] = M; return A


def cumulative(Ts):
    """C_f maps frame-f coords -> frame-0 coords."""
    C = [np.eye(3)]
    for f in range(1, len(Ts)):
        C.append(C[-1] @ to3(Ts[f]))
    return C


def decompose(C, cx, cy):
    """Similarity about the frame centre: (tx, ty, theta, ln s)."""
    out = []
    for A in C:
        # re-express about centre so tx,ty are small & independent of rotation
        Tc = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]); Ti = np.linalg.inv(Tc)
        B = Ti @ A @ Tc
        a, b = B[0, 0], B[1, 0]
        s = np.hypot(a, b); th = np.arctan2(b, a)
        out.append([B[0, 2], B[1, 2], th, np.log(s)])
    return np.array(out)


def compose(p, cx, cy):
    tx, ty, th, ls = p
    s = np.exp(ls)
    R = np.array([[s * np.cos(th), -s * np.sin(th), tx], [s * np.sin(th), s * np.cos(th), ty], [0, 0, 1]])
    Tc = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]); Ti = np.linalg.inv(Tc)
    return Tc @ R @ Ti


def stabilising_warps(C, win=31, poly=2):
    """B_f = C~_f C_f^-1 : frame f -> 'stabilised' coords (near identity)."""
    cx, cy = FULL_W / 2, FULL_H / 2
    P = decompose(C, cx, cy)
    w = min(win, len(P) - (1 - len(P) % 2))
    Ps = np.stack([savgol_filter(P[:, k], w, poly, mode="interp") for k in range(4)], 1)
    Bs = [compose(Ps[f], cx, cy) @ np.linalg.inv(C[f]) for f in range(len(C))]
    return Bs, P, Ps


# ---------------------------------------------------------------- 2. diver statistics
def torso_centroid(m):
    """Centroid of the thick core (distance transform > 55% of max): head+torso, not limbs."""
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    if d.max() < 1:
        return None
    ys, xs = np.nonzero(d > 0.55 * d.max())
    return float(xs.mean()), float(ys.mean())


def diver_stats(masks_bool_list):
    rows = []
    for m in masks_bool_list:
        ys, xs = np.nonzero(m)
        bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        tc = torso_centroid(m) or ((bx0 + bx1) / 2, (by0 + by1) / 2)
        rows.append(dict(x0=int(bx0), x1=int(bx1), y0=int(by0), y1=int(by1), tx=tc[0], ty=tc[1], area=int(m.sum())))
    return rows


# ---------------------------------------------------------------- 3. L1 crop path
def l1_path(targets, lo, hi, weights, dmax_hc=None, w_fit=None, orders=(1, 2, 3), lams=(1.0, 8.0, 40.0), smooth_mult=(1.0, 1.0, 1.0), under_hc=0.0):
    """Joint LP over 3 series (cx, cy, hc). Variables: p (3T) + slack for |p - tgt| and |D^k p| terms.
    Hard constraints: crop rectangle inside valid region (lo/hi per frame are rects [x_lo,x_hi,y_lo,y_hi]),
    and |hc_t - hc_{t-1}| <= dmax_hc. under_hc > 0 adds an extra cost on a crop SMALLER than the hc target
    (arms / fingertips cut off) on top of the symmetric |p - tgt| fit."""
    T = targets.shape[0]
    nv = 3 * T
    # unknown vector: [p (3T) | e_fit (3T) | e_k (3T each order) | e_under (T)]
    n_e = [3 * T] + [3 * (T - k) for k in orders] + [T]
    off = [nv]
    for ne in n_e:
        off.append(off[-1] + ne)
    ntot = off[-1]
    c = np.zeros(ntot)
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(row_entries, b):
        nonlocal r
        for j, v in row_entries:
            rows.append(r); cols.append(j); vals.append(v)
        rhs.append(b); r += 1

    # |p - tgt| <= e
    for s in range(3):
        for t in range(T):
            i = s * T + t
            e = off[0] + i
            c[e] = weights[s] * (w_fit[t] if w_fit is not None else 1.0)
            add([(i, 1), (e, -1)], targets[t, s])
            add([(i, -1), (e, -1)], -targets[t, s])
    # derivative slacks
    for oi, k in enumerate(orders):
        from math import comb
        coef = [((-1) ** (k - j)) * comb(k, j) for j in range(k + 1)]
        for s in range(3):
            for t in range(T - k):
                e = off[oi + 1] + s * (T - k) + t
                c[e] = lams[oi] * smooth_mult[s]
                ent = [(s * T + t + j, coef[j]) for j in range(k + 1)]
                add(ent + [(e, -1)], 0.0)
                add([(i, -v) for i, v in ent] + [(e, -1)], 0.0)
    if under_hc > 0:
        for t in range(T):
            e = off[len(orders) + 1] + t
            c[e] = under_hc
            add([(2 * T + t, -1), (e, -1)], -targets[t, 2])             # tgt_hc - hc_t <= e_under
    A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(r, ntot)); b_ub = np.array(rhs)
    # geometric constraints (all linear in cx, cy, hc)
    g_rows, g_cols, g_vals, g_rhs = [], [], [], []
    gr = 0
    for t in range(T):
        x_lo, x_hi, y_lo, y_hi = lo[t][0], hi[t][0], lo[t][1], hi[t][1]
        cxi, cyi, hci = t, T + t, 2 * T + t
        for ent, b in (([(cxi, -1), (hci, ASPECT / 2)], -x_lo),     # cx - hw >= x_lo
                       ([(cxi, 1), (hci, ASPECT / 2)], x_hi),       # cx + hw <= x_hi
                       ([(cyi, -1), (hci, 0.5)], -y_lo),
                       ([(cyi, 1), (hci, 0.5)], y_hi),
                       ([(hci, -1)], -HC_MIN)):
            for j, v in ent:
                g_rows.append(gr); g_cols.append(j); g_vals.append(v)
            g_rhs.append(b); gr += 1
    if dmax_hc is not None:
        for t in range(1, T):
            for sgn in (1, -1):
                g_rows += [gr, gr]; g_cols += [2 * T + t, 2 * T + t - 1]; g_vals += [sgn, -sgn]
                g_rhs.append(dmax_hc); gr += 1
    G = sp.csr_matrix((g_vals, (g_rows, g_cols)), shape=(gr, ntot))
    A = sp.vstack([A_ub, G]).tocsr(); b = np.concatenate([b_ub, g_rhs])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * nv + [(0, None)] * (ntot - nv), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    p = res.x[:nv].reshape(3, T).T
    return p


# ---------------------------------------------------------------- 4. composite affine
def out_to_src(B_f, cx, cy, hc):
    """2x3 matrix mapping OUTPUT pixel (u, v) -> SOURCE frame pixel, via stabilised coords."""
    k = hc / OUT_H
    # output px -> stabilised coords
    S = np.array([[k, 0, cx - 0.5 * OUT_W * k + 0.5 * k - 0.5], [0, k, cy - 0.5 * OUT_H * k + 0.5 * k - 0.5], [0, 0, 1]])
    M = np.linalg.inv(B_f) @ S
    return M[:2]


def render_crop(src_rgb, M, flip=False):
    """Single-resample warp of src_rgb (float32 HxWx3) to OUT_WxOUT_H via inverse map M (out->src).
    Pre-blur by the downscale factor (anti-alias), then Lanczos."""
    k = float(np.hypot(M[0, 0], M[1, 0]))
    H, W = src_rgb.shape[:2]
    corners = np.array([[0, 0, 1], [OUT_W, 0, 1], [0, OUT_H, 1], [OUT_W, OUT_H, 1]], np.float64) @ M.T
    x0, y0 = np.floor(corners.min(0)).astype(int) - 8; x1, y1 = np.ceil(corners.max(0)).astype(int) + 8
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    roi = np.ascontiguousarray(src_rgb[y0:y1, x0:x1])
    if k > 1.02:
        roi = cv2.GaussianBlur(roi, (0, 0), 0.42 * np.sqrt(max(k * k - 1, 0)) + 0.25 * (k - 1))
    M2 = M.copy(); M2[:, 2] += M[:, :2] @ np.array([0, 0]) + np.array([0, 0])
    # shift the matrix into ROI coordinates
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    out = cv2.warpAffine(roi, M2, (OUT_W, OUT_H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 1)
