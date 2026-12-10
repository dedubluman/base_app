"""Refine the extra-object masks (col/masks2 -> col/masks2_refined). Missing frames = empty masks."""
import sys, cv2, numpy as np; sys.path.insert(0, "/home/user/base_app")
from pathlib import Path
import col.refine as R
NEW = ["far_shaft", "far_plate", "block", "far_frag", "slab", "bowl"]
for n in NEW:
    for f in range(454):
        p = Path(f"/home/user/base_app/col/masks2/{n}/{f:05d}.png")
        if not p.exists(): cv2.imwrite(str(p), np.zeros((1920, 1080), np.uint8))
R.main(0, 454, sys.argv[1:] or NEW, src="col/masks2", dst="col/masks2_refined")
