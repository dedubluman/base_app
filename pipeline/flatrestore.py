"""Pieces that SAM's answer on the plain stretch has and its answer on the flattened view lost (a shoe, the head, the snorkel tip): given back when they clearly differ from the seabed and stick out (a strip along the edge is only another opinion on the edge).  Same frame, SAM's own shape.
   python -m pipeline.flatrestore k n [--dir sam_new] [--old sam_v1all]"""
import argparse
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, flatclick as FC
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--dir", default="sam_new"); ap.add_argument("--old", default="sam_v1all"); a = ap.parse_args(); cv2.setNumThreads(1)
    for i in [i for i in PL.used() if i < 342][a.k::a.n]:                   # later the plain view misjudges the sunlit back by 10-20 px
        s, o = FC.rd(a.dir, i), FC.rd(a.old, i); e, him, k = FC.diff(i); c, lb, st, ce = FC.comp(FC.opn((o > .5) & (s <= .5), 2)); t = []; do = cv2.distanceTransform((s <= .5).astype(np.uint8), cv2.DIST_L2, 5); r = PL.roi(i)
        for j in range(1, c):
            q = lb == j
            if st[j, 4] < 80 or do[q].max() < 14 or (him & (e > 2.0))[q].mean() < .5: continue
            z = cv2.dilate(q.astype(np.uint8), MK.ELL(3)) > 0; s = np.where(z, np.maximum(s, o), s); t.append((int(ce[j][0] + r[0]), int(ce[j][1] + r[1]), int(st[j, 4])))
        if t: s = MK.clean(s); cv2.imwrite(str(WORK / a.dir / f"{i:04d}.png"), (np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)); print(i, t, flush=True)
