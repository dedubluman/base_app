"""Cheap colour-based localiser: proposes a box hint for SAM 3.1 on every frame, independent of
previous masks. Linear discriminant on (B/G, saturation, min-channel, V) trained once on a frame-1
SAM mask; the largest blob of the score map gives the box. SAM does the actual segmentation."""
import json
from pathlib import Path
import cv2, numpy as np


def feats(bgr, scale=0.5):
    f = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    f = cv2.GaussianBlur(f, (0, 0), 2)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    return np.stack([f[..., 0] / (f[..., 1] + 1e-3), hsv[..., 1], f.min(2), hsv[..., 2]], -1)


def train(bgr, mask, scale=0.5):
    X = feats(bgr, scale)
    m = cv2.resize(mask.astype(np.uint8), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_NEAREST)
    inn = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    out = cv2.dilate(m, np.ones((31, 31), np.uint8)) == 0
    a, b = X[inn], X[out]
    S = (np.cov(a.T) + np.cov(b.T)) / 2 + 1e-5 * np.eye(4)
    w = np.linalg.solve(S, a.mean(0) - b.mean(0))
    thr = 0.5 * (a @ w).mean() + 0.5 * (b @ w).mean()
    return {"w": w.tolist(), "thr": float(thr), "scale": scale}


def locate(bgr, T, pad=0.12):
    """-> (normalised xywh box, rough bool mask at half-res)"""
    X = feats(bgr, T["scale"])
    s = X @ np.array(T["w"], np.float32) - T["thr"]
    m = (s > 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None, m > 0
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); x, y, w, h, _ = st[k]
    H, W = m.shape
    x0, y0, x1, y1 = max(x - pad * w, 0), max(y - pad * h, 0), min(x + w * (1 + pad), W), min(y + h * (1 + pad), H)
    return [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], lab == k
