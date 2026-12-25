"""Halo / spill check around the diver on finished frames: Lab of thin rings outside his edge minus the water a little further out,
for our frame, the ungraded source and (anchors) the reference photo.  A halo is a ring offset our grade has and the other two do not.
   python -m pipeline.halo916 f0,f1,.. [dir]"""
import sys
import numpy as np, cv2
from .common import *
from . import plan as PL, look as LK, render916 as R9
RING = [(1, 4), (4, 9), (9, 16)]; FAR = (24, 44)


def rings(lab, al, k=1.0, step=1):
    d = cv2.distanceTransform((al < .02).astype(np.uint8), cv2.DIST_L2, 5) * step; u8 = lambda a, b: (d >= a) & (d < b); ys, xs = np.nonzero(al > .5); band = np.zeros(al.shape, bool); band[ys.min():int(ys.min() + .8 * (ys.max() - ys.min()))] = True      # upper body: no shadow below
    ang = (np.arctan2(*np.meshgrid(np.arange(al.shape[0]) - ys.mean(), np.arange(al.shape[1]) - xs.mean(), indexing="ij")) / np.pi * 8).astype(int); o = []
    for a, b in RING:
        v = []
        for s in np.unique(ang[band]):                              # compare inside the same angular sector: background gradients cancel
            q, f = band & (ang == s) & u8(a, b), band & (ang == s) & u8(*FAR)
            if q.sum() > 30 / step and f.sum() > 60 / step: v.append(np.median(lab[q], 0) - np.median(lab[f], 0))
        o.append(np.median(v, 0) if v else [np.nan] * 3)
    return np.array(o)


if __name__ == "__main__":
    fr = [int(v) for v in sys.argv[1].split(",")]; d = sys.argv[2] if len(sys.argv) > 2 else "crop"; R = R9.Renderer(); cv2.setNumThreads(1); from .sheet916 import ref_crop
    for i in fr:
        x, al, ge, _, _, _ = R.inputs(i)
        if al.max() < .5: continue
        s = lambda r: " | ".join("%5.1f %5.1f %5.1f" % tuple(v) for v in r); print(f"f{i} ring px {RING}  ours   {s(rings(LK.to_lab(load16(WORK / d / f'{i:04d}.png')), al))}"); print(f"{'':32s}source {s(rings(LK.to_lab(x), al))}")
        for rk in (1, 2):
            if ANCHORS[rk] == i: print(f"{'':32s}photo  {s(rings(LK.to_lab(ref_crop(rk)), al))}")
