"""Per-frame SAM masks in ROI coordinates (soft, bicubic from the 288x288 outputs), combined from the three SAM answers of the SAME frame:
detector (text + box), interactive (negative points) and interactive (seeded with the skin part, recovers hazy lower legs).
Loose islands are removed; parts are available the same way."""
import numpy as np, cv2
from .common import *
from . import plan as PL
from .sam_frames import PARTS
ELL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def load(i):
    z = np.load(WORK / "sam" / f"{i:04d}.npz"); o = {k: z[k] for k in z.files}; f = WORK / "sam_fix" / f"{i:04d}_parts.npz"
    if f.exists(): q = np.load(f); o.update({k: q[k] for k in q.files})                      # re-prompted parts of this very frame
    return o


def to_roi(m, cb, i):
    r = PL.roi(i); o = np.zeros((r[3] - r[1], r[2] - r[0]), np.float32); w, h = int(cb[2] - cb[0]), int(cb[3] - cb[1])
    u = cv2.resize(cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), .6), (w, h), interpolation=cv2.INTER_CUBIC); o[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]] = np.clip(u, 0, 1); return o


def clean(m, keep=.03, maxhole=.004):
    """keep the main body and big detached pieces close to it; fill pin holes"""
    b = (m > .5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1: return m
    big = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax()); A = st[big, cv2.CC_STAT_AREA]; near = cv2.dilate((lab == big).astype(np.uint8), ELL(12)) > 0; ok = np.zeros(n, bool); ok[big] = True
    for k in range(1, n):
        if k != big and st[k, cv2.CC_STAT_AREA] > keep * A * .2 and near[lab == k].any(): ok[k] = True
    m = np.where(ok[lab] | (b == 0), m, 0); inv = (m <= .5).astype(np.uint8); n2, l2, s2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for k in range(1, n2):
        if s2[k, cv2.CC_STAT_AREA] < maxhole * A * .25: m = np.where(l2 == k, 1.0, m)
    return m.astype(np.float32)


def combine(z):
    """288x288 consensus in [0,255]: at least two of the three SAM answers must agree (median)"""
    a = [z["det"], z["ref"]] + ([z["un"]] if "un" in z else []); return np.median(np.stack(a).astype(np.float32), 0) if len(a) == 3 else np.mean(a, 0).astype(np.float32)


def sam_mask(i, z=None):
    """soft SAM diver mask in ROI coordinates, or None if he is out of frame"""
    f = WORK / "sam_fix" / f"{i:04d}.png"
    if f.exists(): return cv2.imread(str(f), 0).astype(np.float32) / 255
    z = z or load(i)
    if "det" not in z: return None
    m = clean(to_roi(combine(z), z["cb"], i)); return m if (m > .5).sum() > 150 else None


def parts(i, z=None):
    z = z or load(i); return {n: (to_roi(z[f"p{k}"], z["cb"], i) if f"p{k}" in z else None, z[f"s{k}"] if f"s{k}" in z else np.zeros(0)) for k, n in enumerate(PARTS)}
