#!/usr/bin/env python3
"""Contrast-enhanced copies of the frames, used ONLY as SAM 3.1 input.

CLAHE on the L channel (LAB) + a light unsharp mask, so the translucent
pectoral fin separates from the sand. The colour grade always reads the
original, untouched frames in work/frames/.
"""
import sys
from pathlib import Path
import cv2, numpy as np

def enhance(bgr, clip=3.0, grid=8, sharp=0.6, sigma=2.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), sigma)
    return cv2.addWeighted(out, 1 + sharp, blur, -sharp, 0)

if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
    only = set(int(x) for x in sys.argv[3:]) if len(sys.argv) > 3 else None
    for p in sorted(src.glob("*.jpg")):
        if only is None or int(p.stem) in only:
            cv2.imwrite(str(dst / p.name), enhance(cv2.imread(str(p))), [cv2.IMWRITE_JPEG_QUALITY, 97])
