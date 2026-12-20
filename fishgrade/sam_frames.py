"""Downscale the stabilized frames to SAM's native size (~1008 px long side) as JPEGs."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from fishgrade.common import *  # noqa

SAM_W, SAM_H = 1008, 882          # 3840x3360 -> same aspect
FR_DIR = SAM_DIR / "frames"


def _one(i):
    out = FR_DIR / f"{i:05d}.jpg"
    if out.exists():
        return
    a = cv2.imread(str(frame_path(i)), cv2.IMREAD_UNCHANGED)             # BGR uint16
    a = cv2.resize(a, (SAM_W, SAM_H), interpolation=cv2.INTER_AREA)
    a8 = np.clip(np.rint(a / 257.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out), a8, [cv2.IMWRITE_JPEG_QUALITY, 97])


def prep_sam_frames():
    FR_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_one, range(N)))
    return FR_DIR


if __name__ == "__main__":
    print(prep_sam_frames())
