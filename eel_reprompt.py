#!/usr/bin/env python3
"""Re-prompt SAM 3.1 ("moray eel") on given frames and re-propagate a window from each (edge-stability fix).

    .cache/eel/venv/bin/python eel_reprompt.py 263 270 [--window 30]
Originals are kept in masks_raw_orig/. Frames are overwritten in masks_raw/ only for objects that continue the
previous frame's mask (IoU >= 0.8); otherwise the old masks stay.
"""
import argparse, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2, numpy as np
import eel_sam as s
from shades.config import Masking
from shades.masking import _build_predictor, _iou

ap = argparse.ArgumentParser()
ap.add_argument("frames", type=int, nargs="+")
ap.add_argument("--window", type=int, default=30)
a = ap.parse_args()
orig = s.WORK / "masks_raw_orig"
if not orig.exists():
    shutil.copytree(s.RAW, orig)
paths = sorted(s.FRAMES.glob("*.jpg")); n = len(paths)
h, w = cv2.imread(str(paths[0])).shape[:2]
pred, _ = _build_predictor(Masking(max_num_objects=4, detector_batch=2), s.REPO, s.REPO / ".cache")
for t in a.frames:
    t0 = time.time()
    cs, ce = t, min(n, t + a.window)
    objs = s.run_session(pred, paths[cs:ce], 0)
    prev = s.read_mask(t - 1)
    cand = [o for o in objs if 0 in objs[o]]
    oid = max(cand, key=lambda o: _iou(objs[o][0][0], prev)) if cand else None
    iou = _iou(objs[oid][0][0], prev) if oid is not None else 0
    if oid is None or iou < 0.8:
        s.log(f"frame {t}: re-prompt gave iou {iou:.2f} with previous frame -> kept old masks")
        continue
    for li in range(ce - cs):
        m, _ = objs[oid].get(li, (None, None))
        if m is not None:
            cv2.imwrite(str(s.RAW / f"{cs + li:05d}.png"), m.astype(np.uint8) * 255)
    s.log(f"frame {t}: re-prompted + re-propagated {cs}-{ce - 1} (iou with prev {iou:.3f}) in {time.time() - t0:.0f}s")
