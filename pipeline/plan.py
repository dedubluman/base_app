"""Clip facts (seconds from frame 0, boxes in 3840x3360 px) interpolated to every source frame, and the ROI each frame needs."""
import json
import numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "work"
FPS = 30000 / 1001; FW, FH = 3840, 3360; NSRC = 969
BOX = {0: (1934, 2229, 2219, 2560), 5.4: (1776, 2226, 2148, 2565), 8: (1915, 2414, 2165, 2697), 12: (1979, 2265, 2240, 2600), 14.4: (1958, 2434, 2238, 2833),
       16: (1873, 2806, 2181, 3292), 22.4: (1895, 2922, 2112, 3357), 25.6: (1907, 2497, 2146, 3232), 28.33: (1824, 1890, 2124, 2992), 30.4: (1857, 1759, 2186, 2877), 31.2: (1906, 1982, 2212, 3246)}
CROP_W = [(0, 900), (3.5, 900), (4.8, 720), (6.4, 720), (9, 780), (13.9, 880), (15, 1000), (16, 1200), (17.5, 1600), (24.5, 1600), (26.2, 1500), (27.6, 1300), (30, 1300), (31.2, 1450)]


def ease(t, pts):
    """smoothstep between points"""
    x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float); t = np.atleast_1d(np.asarray(t, float))
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2); f = np.clip((t - x[k]) / (x[k + 1] - x[k]), 0, 1)
    return y[k] + (y[k + 1] - y[k]) * f * f * (3 - 2 * f)


def box_at(i):
    T = sorted(BOX); return np.array([np.interp(i / FPS, T, [BOX[t][k] for t in T]) for k in range(4)])


def crop_guess(i):
    """approximate 9:16 crop (x0, y0, w, h) around the interpolated diver box"""
    t = i / FPS; w = float(ease(t, CROP_W)[0]); h = w * 16 / 9; b = box_at(i); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    pos = float(np.interp(t, [0, 13, 16], [.58, .58, .70])); y0 = min(cy - pos * h, FH - h)
    return cx - w / 2, max(y0, 0), w, h


def roi(i):
    """even-aligned ROI with a generous margin (stabilisation, box uncertainty, SAM crop)"""
    x, y, w, h = crop_guess(i); mx, my = max(.17 * w, 170), max(.12 * h, 190)
    x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(FW, x + w + mx), min(FH, y + h + my)
    return int(x0) // 2 * 2, int(y0) // 2 * 2, int(np.ceil(x1 / 2)) * 2, int(np.ceil(y1 / 2)) * 2


def used():
    return json.loads((W / "timemap.json").read_text())["used"]
