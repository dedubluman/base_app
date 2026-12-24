"""Clip facts (seconds from frame 0, boxes in 3840x3360 px) interpolated to every source frame, and the ROI each frame needs."""
import json
import numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "work"
FPS = 60000 / 1001; FW, FH = 3840, 3360; NSRC = 1609; GONE = 20.2               # no diver from GONE on
BOX = {0: (720, 0, 2560, 3360), .25: (240, 0, 2800, 3360), .5: (930, 0, 2840, 2280), .75: (1190, 0, 2800, 1880), 1.5: (1130, 0, 2850, 1790), 2.5: (1000, 0, 2570, 1730), 3.5: (980, 40, 2450, 1800),
       6: (920, 50, 2390, 1850), 9: (980, 50, 2440, 1950), 12: (750, 40, 2270, 2060), 13.5: (730, 0, 2280, 2200), 15.1: (690, 60, 2390, 1900), 16: (760, 0, 2390, 1850), 16.3: (850, 0, 2600, 1850), 16.55: (1270, 0, 3150, 1800),
       16.8: (1870, 0, 3840, 1870), 17.1: (1840, 0, 3840, 1850), 17.25: (1950, 0, 3770, 1900), 17.5: (690, 0, 2690, 1920), 17.75: (710, 0, 2380, 1840), 18.5: (690, 0, 2400, 1880), 19.2: (740, 0, 2420, 1960),
       19.5: (1960, 0, 3620, 1950), 19.75: (1990, 0, 3840, 1850), 20: (1780, 1500, 3840, 3360)}
CROP_W = [(0, 1830), (2, 1830), (2.7, 1760), (3.25, 1700), (3.8, 1600), (4.6, 1720), (6, 1760), (12.5, 1760), (13.8, 1800), (16, 1800), (16.3, 1830), (21.4, 1830), (25.7, 1800), (26.8, 1700)]
CROP_X = [(16.3, .45), (16.8, .73), (17.2, .73), (17.5, .44)], [(19.4, .42), (20.4, .50), (21.4, .46), (24.2, .35), (25.6, .35), (26.8, .40)]          # crop centre / frame width where he is not followed
TESTS = [.25, 1.5, 3.504, 8.7, 13.5, 15.115, 16.8, 17.75, 19.0, 19.7, 22.5, 26.493]


def ease(t, pts):
    """smoothstep between points"""
    x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float); t = np.atleast_1d(np.asarray(t, float))
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2); f = np.clip((t - x[k]) / (x[k + 1] - x[k]), 0, 1)
    return y[k] + (y[k + 1] - y[k]) * f * f * (3 - 2 * f)


def box_at(i):
    T = sorted(BOX); return np.array([np.interp(i / FPS, T, [BOX[t][k] for t in T]) for k in range(4)])


def center_x(t):
    """planned crop centre (source px) from the clip facts; cam916 refines it with the measured boxes"""
    a, b = CROP_X
    if t < a[0][0]:
        s = np.arange(max(t - .5, 0), t + .5, .05); return float(np.mean([(box_at(q * FPS)[0] + box_at(q * FPS)[2]) / 2 for q in s]))
    if t <= a[-1][0]: return float(ease(t, a)[0]) * FW
    if t < b[0][0]: q = box_at(t * FPS); f = min((t - 17.5) / .25, (19.4 - t) / .25, 1); return f * (q[0] + q[2]) / 2 + (1 - f) * (.44 if t < 18.5 else .42) * FW
    return float(ease(t, b)[0]) * FW


def crop_guess(i):
    """approximate 9:16 crop (x0, y0, w, h): it hangs from the top edge of the source until t 20.4"""
    t = i / FPS; w = float(ease(t, CROP_W)[0]); h = w * 16 / 9; f = float(ease(t, [(20.4, 0), (21.4, 1)])[0]); y = 50 * (1 - f) + (FH - h) / 2 * f; return center_x(t) - w / 2, min(y, FH - h), w, h


def roi(i):
    """even-aligned ROI, full height: planned crop with a margin (stabiliser, box uncertainty) joined with his box + 15 % (SAM crop)"""
    x, y, w, h = crop_guess(i); x0, x1 = x - 230, x + w + 230
    if i / FPS < GONE + .1: b = box_at(i); m = .16 * (b[2] - b[0]) + 40; x0, x1 = min(x0, b[0] - m), max(x1, b[2] + m)
    return int(max(x0, 0)) // 2 * 2, 0, int(np.ceil(min(x1, FW) / 2)) * 2, FH


def tm(): return json.loads((W / "timemap.json").read_text())
def used(): return tm()["used"]
def means(): return set(tm()["mean"])
def dups(): return set(json.loads((W / "dups.json").read_text()))
def tests(): U = np.array(used()); return [int(U[np.argmin(np.abs(U / FPS - t))]) for t in TESTS]
