"""The two (original, graded) reference pairs.

Pair A: source frame 133  <->  inputs/refs/ref_graded_A.jpg  (IMG_2279)
Pair B: source frame 237  <->  inputs/refs/ref_graded_B.jpg  (IMG_2278)
The graded stills are 1097x960 exports of the same frames; they are resized to the
source frame size (pair A also needs a ~3 px / 0.5 % affine registration, found by
ECC on edge maps).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
REFS = REPO / "inputs" / "refs"
PAIR_FRAME = {"A": 133, "B": 237}
_WARP_A = np.array([[1.0067, -0.001, -1.1221], [0.0003, 1.0042, -2.8633]], np.float32)


def load_pair(k: str):
    """Returns (orig uint8 RGB, graded-reference uint8 RGB registered to it, frame index)."""
    from cine_util import frame
    fi = PAIR_FRAME[k]
    ref = cv2.cvtColor(cv2.imread(str(REFS / f"ref_graded_{k}.jpg")), cv2.COLOR_BGR2RGB)
    o = frame(fi).copy()
    h, w = o.shape[:2]
    r = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
    if k == "A":
        r = cv2.warpAffine(r, _WARP_A, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
    return o, r, fi
