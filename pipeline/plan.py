"""Clip facts (seconds from frame 0, boxes in 3840x3360 px) interpolated to every source frame, and the ROI each frame needs."""
import json
import numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "work"
FPS = 30000 / 1001; FW, FH = 3840, 3360; NSRC = 424
BOX = {0: (1348, 2400, 1916, 3132), 1: (1284, 2112, 1788, 2804), 2.1: (1280, 2028, 1840, 2844), 3: (1100, 2144, 1820, 2704), 4: (852, 2324, 1632, 2848), 4.8: (764, 2332, 1796, 2920), 5.4: (1128, 2120, 1892, 2816), 6.4: (1396, 2360, 2016, 3100),
       7.4: (1500, 2204, 2216, 2940), 8.4: (1844, 2292, 2468, 3004), 9.33: (1556, 1976, 2360, 2980), 10.3: (1664, 2164, 2180, 2960), 11.3: (1920, 2184, 2432, 2832), 12.3: (1988, 2376, 2540, 3052), 13.1: (1972, 2068, 2464, 2720), 14.13: (1780, 2528, 2232, 3348)}
# dark branching plant beside him (centre, source px): never part of the mask
PLANT = {0: (2110, 2840), 2: (2020, 2420), 4: (1665, 2740), 5: (1810, 2655), 6: (1890, 2595), 7: (1950, 2365), 8: (2310, 2555), 9: (2305, 2425), 10: (2105, 2330), 11: (2255, 2355), 12: (2190, 2460), 13: (2250, 2250), 14: (2070, 2850)}
CROP_W = 1500; POS = .78                                             # constant crop width (no zoom); middle of his box at 78 % of the frame height


def ease(t, pts):
    """smoothstep between points"""
    x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float); t = np.atleast_1d(np.asarray(t, float))
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2); f = np.clip((t - x[k]) / (x[k + 1] - x[k]), 0, 1)
    return y[k] + (y[k + 1] - y[k]) * f * f * (3 - 2 * f)


def plant_at(i): T = sorted(PLANT); return np.array([np.interp(i / FPS, T, [PLANT[t][k] for t in T]) for k in range(2)])


def box_at(i):
    T = sorted(BOX); return np.array([np.interp(i / FPS, T, [BOX[t][k] for t in T]) for k in range(4)])


def crop_guess(i):
    """approximate 9:16 crop (x0, y0, w, h) around the interpolated diver box"""
    w = float(CROP_W); h = w * 16 / 9; b = box_at(i); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    y0 = min(cy - POS * h, FH - h)
    return cx - w / 2, max(y0, 0), w, h


def roi(i):
    """even-aligned window around him: his box (+-60 px uncertainty) plus 420 px (matte crop, clean-plate tests within 400 px)"""
    x0, y0, x1, y1 = box_at(i); m = 480; x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(FW, x1 + m), min(FH, y1 + m)
    return int(x0) // 2 * 2, int(y0) // 2 * 2, int(np.ceil(x1 / 2)) * 2, int(np.ceil(y1 / 2)) * 2


def bgroi(i):
    """what the 9:16 crop needs of frame i: its camera window (work/cam.json) + 24 px; before the camera is planned the guessed crop with a wide margin"""
    f = W / "cam.json"
    if f.exists():
        global _CAM
        try: _CAM
        except NameError: _CAM = json.loads(f.read_text())
        M = np.array(_CAM[str(i)]); c = np.array([[0, 0, 1], [1080, 0, 1], [0, 1920, 1], [1080, 1920, 1]]) @ M.T; x0, y0 = c.min(0) - 24; x1, y1 = c.max(0) + 24
    else: x, y, w, h = crop_guess(i); x0, y0, x1, y1 = x - 255, y - 320, x + w + 255, y + h + 320
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(FW, x1), min(FH, y1); return int(x0) // 2 * 2, int(y0) // 2 * 2, int(np.ceil(x1 / 2)) * 2, int(np.ceil(y1 / 2)) * 2


def used():
    return json.loads((W / "timemap.json").read_text())["used"]
