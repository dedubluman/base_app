"""Mask of a frame = agreement of SAM's three answers on the flattened view (sam_flat).  SAM's earlier answer on the plain stretch is used only to close what the new one leaves open in the same frame:
pin holes inside him, and the shaded piece that joins a loose hand / foot to the body.  -> work/<dst>/NNNN.png        python -m pipeline.flatmask k n [--src work/sam_fix_v1] [--dst sam_new]"""
import argparse, json
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, sam_flat as FL
cc = lambda m: cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)


def ground(q, e, k):
    """a hole that shows the seabed (finger ring, gap between arm and body): close to the clean plate and much closer than what surrounds it"""
    y, x = np.nonzero(q); b = np.s_[max(y.min() - 14, 0):y.max() + 15, max(x.min() - 14, 0):x.max() + 15]; h = q[b].astype(np.uint8); rim = (cv2.dilate(h, MK.ELL(12)) > 0) & (cv2.dilate(h, MK.ELL(4)) == 0); c = cv2.erode(h, MK.ELL(2)) > 0; c = c if c.sum() > 15 else h > 0
    if k[b][c].mean() < .5: return False
    v = float(np.median(e[b][c])); return v < 5.5 and float(np.median(e[b][rim])) > 1.8 * v


def build(i, src):
    A = FL.soft(i); s = np.median(np.stack(A), 0) if len(A) == 3 else np.mean(A, 0); old = cv2.imread(str(WORK / src / f"{i:04d}.png"), 0); old = old.astype(np.float32) / 255 if old is not None else MK.clean(MK.to_roi(MK.combine(MK.load(i)), MK.load(i)["cb"], i)); o = old > .5; info = dict(hole=0, link=0, drop=0)
    m = s > .5; n, lb, st, _ = cc(m); big = 1 + int(st[1:, 4].argmax()); near = cv2.dilate(o.astype(np.uint8), MK.ELL(6)) > 0
    for k in range(1, n):                                    # loose pieces: kept if SAM's other view of this frame has them too
        q = lb == k
        if k != big and (st[k, 4] < 120 or (o[q].mean() < .5)): s = np.where(q, 0, s); info["drop"] += int(st[k, 4])
    from .flatclick import diff; e, _, kn = diff(i)
    m = s > .5; n, lb, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    for k in range(1, n):                                    # holes: tiny, or solid in the other view, never one that shows the seabed
        q = lb == k
        if st[k, 4] >= 60 and st[k, 4] < 4000 and ground(q, e, kn): continue
        if st[k, 4] < 150 or (st[k, 4] < 4000 and o[q].mean() > .9): s = np.where(q, 1, s); info["hole"] += int(st[k, 4])
    m = s > .5; n, lb, st, _ = cc(m)
    if n > 2:
        big = 1 + int(st[1:, 4].argmax()); g = cv2.morphologyEx((o & ~m).astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(2)); c, gl, gs, _ = cc(g)
        for k in range(1, c):
            t = set(np.unique(lb[cv2.dilate((gl == k).astype(np.uint8), MK.ELL(4)) > 0])) - {0}
            if big in t and len(t) > 1: s = np.where(cv2.dilate((gl == k).astype(np.uint8), MK.ELL(3)) > 0, np.maximum(s, old), s); info["link"] += int(gs[k, 4])
    return s, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--src", default="sam_fix_v1"); ap.add_argument("--dst", default="sam_new"); ap.add_argument("--frames"); a = ap.parse_args(); cv2.setNumThreads(1); (WORK / a.dst).mkdir(exist_ok=True)
    for i in ([int(v) for v in a.frames.split(",")] if a.frames else PL.used())[a.k::a.n]:
        if not (FL.OUT / f"{i:04d}.npz").exists(): continue
        s, e = build(i, a.src); cv2.imwrite(str(WORK / a.dst / f"{i:04d}.png"), (np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)); print(i, e, "parts", [int(v) for v in sorted(cc(s > .5)[2][1:, 4])[::-1]], flush=True)
