#!/usr/bin/env python3
"""Per-frame exposure normalisation: gentle, temporally smoothed pull toward the
reference median luma (0.393 measured on the calibration frames), strength 0.7 so
natural lighting changes are kept. Writes work/exposure.json (gain per frame)."""
import json, glob
import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
TARGET, STRENGTH, SIGMA = 0.393, 0.7, 10
fs = sorted(glob.glob("work/frames/*.jpg"))
med = np.array([np.median(cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_4).astype(np.float32).mean(-1) / 255) for f in fs])
sm = gaussian_filter1d(med, SIGMA, mode="nearest")
gain = (TARGET / sm) ** STRENGTH
json.dump({"gain": gain.tolist(), "median": med.tolist()}, open("work/exposure.json", "w"))
print("frames", len(fs), "median luma range", med.min().round(3), med.max().round(3), "gain range", gain.min().round(3), gain.max().round(3))
