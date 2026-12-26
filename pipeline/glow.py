"""Glow of the white shorts in the water (t 3.2-10): sand 20-40 px beside the cloth is 5-7 L* brighter than further away after the grade.  Zone = up to R source px around the shorts of the same frame; there the background
comes from the clean plate, the plate is levelled without these pixels, and the low-pass colour map leaves them out (or the look would put the brightness back)."""
import functools
import numpy as np, cv2
from .common import *
from . import plan as PL
R = 90; T0, T1, T2, T3 = 92, 102, 286, 300                      # not before: the soft dark area beside him at the start is his shadow and stays


def amount(i): return float(np.clip(min((i - T0) / (T1 - T0), (T3 - i) / (T3 - T2)), 0, 1))


@functools.lru_cache(40)
def dist(i):
    """distance (source px) to the shorts on the ROI grid of the used frame i; big where there are none"""
    f = WORK / "cls" / f"{i:04d}.png"; m = (cv2.imread(str(f))[..., 1] > 127).astype(np.uint8); al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0) > 127; m = cv2.morphologyEx(m * al.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return cv2.distanceTransform(m ^ 1, cv2.DIST_L2, 5) if m.sum() > 1500 else np.full(m.shape, 1e4, np.float32)


def zone(i, r=R):
    """bool on the ROI grid: inside the glow"""
    return dist(i) < r * amount(i) if amount(i) > 0 else np.zeros(dist(i).shape, bool)


def whole(j, w, h, extra=0, force=False):
    """zone of any source frame on a w x h map of the whole frame (frames without their own class map take the nearest used one, a little wider)"""
    o = np.zeros((h, w), np.uint8)
    if amount(j) <= 0 and not force: return o > 0
    k = min(PL.used(), key=lambda u: abs(u - j)); r = PL.roi(k); z = (dist(k) < R * (1 if force else amount(j)) + extra + 12 * abs(k - j)).astype(np.uint8); sx, sy = w / PL.FW, h / PL.FH; a = [int(round(v)) for v in (r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy)]
    a = [max(a[0], 0), max(a[1], 0), min(a[2], w), min(a[3], h)]; o[a[1]:a[3], a[0]:a[2]] = cv2.resize(z, (a[2] - a[0], a[3] - a[1]), interpolation=cv2.INTER_NEAREST); return o > 0
