#!/usr/bin/env python3
"""Find the video frame behind each reference still (and check the decode)."""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa

n = len(list(FRAMES.glob("*.png")))
small = []
for i in range(n):
    f = cv2.imread(str(frame_path(i)))
    small.append(cv2.resize(f, (308, 270), interpolation=cv2.INTER_AREA).astype(np.float32))
small = np.stack(small)

res = {}
for k, (o, g) in enumerate(REF_PAIRS):
    ref_o = cv2.imread(str(UPLOADS / o))
    ref_g = cv2.imread(str(UPLOADS / g))
    s = cv2.resize(ref_o, (308, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
    mae = np.abs(small - s).mean((1, 2, 3))
    best = int(mae.argmin())
    # full-res check of the decode
    full = cv2.imread(str(frame_path(best))).astype(np.float32)
    full_mae = np.abs(full - ref_o.astype(np.float32)).mean(0).mean(0)  # per-channel BGR
    # signed bias: is the decode globally brighter/darker than the still?
    bias = (full - ref_o.astype(np.float32)).mean((0, 1))
    srt = np.sort(mae)
    print(f"pair {k}: orig {ref_o.shape[1]}x{ref_o.shape[0]} graded {ref_g.shape[1]}x{ref_g.shape[0]} "
          f"-> frame {best} (mae {mae[best]:.2f}, next best {srt[1]:.2f}) "
          f"full-res MAE BGR {np.round(full_mae, 2)} bias BGR {np.round(bias, 2)}")
    res[k] = {"orig": o, "graded": g, "frame": best, "mae": float(mae[best])}
(WORK / "ref_match.json").write_text(json.dumps(res, indent=1))
