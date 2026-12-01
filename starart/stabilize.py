"""Temporal matte stabilisation: outlier detection, flow-assisted repair,
flow-warped temporal smoothing, morphological cleanup.  Pure OpenCV/NumPy."""
from __future__ import annotations
import cv2
import numpy as np

FS = 4  # flow computed at 1/4 resolution


def small_gray(frame_bgr):
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (g.shape[1] // FS, g.shape[0] // FS), interpolation=cv2.INTER_AREA)


def flow_to_full(flow, size):
    """Upsample a (h/FS,w/FS,2) flow to full size and build remap grids."""
    h, w = size
    f = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * FS
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return gx + f[..., 0], gy + f[..., 1]


def warp(mask_f32, grid):
    return cv2.remap(mask_f32, grid[0], grid[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Flows:
    """Lazy cache of Farneback flows cur->neighbour on small gray frames."""
    def __init__(self, grays, full_size):
        self.g, self.size, self.c = grays, full_size, {}

    def grid(self, t, k):
        key = (t, t + k)
        if key not in self.c:
            fl = cv2.calcOpticalFlowFarneback(self.g[t], self.g[t + k], None, 0.5, 4, 21, 3, 5, 1.1, 0)
            self.c[key] = flow_to_full(fl, self.size)
            if len(self.c) > 40:
                self.c.pop(next(iter(self.c)))
        return self.c[key]


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def diagnose(masks, flows, z=3.5):
    """Per frame: area, centroid, IoU with flow-warped neighbours. Flags frames
    whose neighbour-IoU is low or whose area jumps off the local median."""
    n = len(masks)
    area = np.array([m.sum() for m in masks], np.float64)
    ious = np.ones(n)
    for t in range(n):
        v = []
        for k in (-1, 1):
            if 0 <= t + k < n:
                w = warp(masks[t + k].astype(np.float32), flows.grid(t, k)) > 0.5
                v.append(iou(masks[t], w))
        ious[t] = min(v) if v else 1.0
    med = np.array([np.median(area[max(0, t - 4):t + 5]) for t in range(n)])
    rel = np.abs(area - med) / np.maximum(med, 1)
    flag = (ious < 0.80) | (rel > 0.18) | (area < 30)
    return {"area": area, "iou_nb": ious, "area_dev": rel, "flag": flag}


def temporal_alpha(masks, flows, repair=None, radius=2, strong=(0.4, 0.6)):
    """Flow-warped weighted vote of neighbouring masks -> soft alpha per frame.
    `repair` is a set of frames whose own mask is distrusted (weight 0)."""
    n = len(masks)
    repair = repair or set()
    out = []
    for t in range(n):
        acc = np.zeros(masks[0].shape, np.float32); ws = 0.0
        for k in range(-radius, radius + 1):
            s = t + k
            if not (0 <= s < n) or (s in repair and k != 0 and False):
                continue
            if s in repair:
                continue
            wk = {0: 3.0, 1: 2.0, 2: 1.0}[abs(k)]
            m = masks[s].astype(np.float32)
            acc += wk * (m if k == 0 else warp(m, flows.grid(t, k)))
            ws += wk
        if ws == 0:   # every neighbour distrusted -> fall back to the plain vote rather than an empty matte
            for k in range(-radius, radius + 1):
                s2 = t + k
                if 0 <= s2 < n:
                    wk = {0: 3.0, 1: 2.0, 2: 1.0}[abs(k)]
                    m = masks[s2].astype(np.float32)
                    acc += wk * (m if k == 0 else warp(m, flows.grid(t, k))); ws += wk
        a = acc / max(ws, 1e-6)
        lo, hi = strong
        a = np.clip((a - lo) / (hi - lo), 0, 1)
        out.append(a * a * (3 - 2 * a))
    return out


def cleanup(alpha, keep="largest", min_frac=0.02, close=3, fill=True):
    b = (alpha > 0.5).astype(np.uint8)
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close + 1, 2 * close + 1))
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if n > 1:
        areas = st[1:, cv2.CC_STAT_AREA]
        keepids = [1 + i for i, a in enumerate(areas) if a >= min_frac * areas.max()] \
            if keep == "all" else [1 + int(areas.argmax())]
        b = np.isin(lab, keepids).astype(np.uint8)
    if fill:
        inv = (1 - b).astype(np.uint8)
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
        for i in range(1, n2):
            if st2[i, cv2.CC_STAT_AREA] < 400 and not (
                    st2[i, 0] == 0 or st2[i, 1] == 0
                    or st2[i, 0] + st2[i, 2] == b.shape[1] or st2[i, 1] + st2[i, 3] == b.shape[0]):
                b[lab2 == i] = 1
    keepzone = cv2.dilate(b, np.ones((9, 9), np.uint8))
    return np.where(keepzone > 0, alpha, 0).astype(np.float32), b.astype(bool)


def feather(alpha, sigma=1.0, shrink=0.0):
    a = cv2.GaussianBlur(alpha, (0, 0), sigma)
    if shrink:
        a = np.clip((a - shrink) / (1 - shrink), 0, 1)
    return a
