"""Halo check around him on A and B, on the photos' own pixel grid: Lab of thin rings outside his edge minus the water a little further out in the
same angular sector, for our frame, the ungraded source and the graded photo. A halo is a ring that ours has and the photo does not.
   python -m pipeline.halo916 [dir | mp4]"""
import sys
import numpy as np, cv2
from .common import *
from . import plan as PL, tested as TS, alpha916 as AL, check916 as CK
RING = [(1, 2.2), (2.2, 4), (4, 7), (7, 11)]; FAR = (13, 24); LIM = 1.0


def rings(lab, al, ins):
    """per ring: median over the angular sectors of (ring - far water), and the share of sectors that are off by more than 5 L*"""
    d = cv2.distanceTransform((al < .02).astype(np.uint8), cv2.DIST_L2, 5); ys, xs = np.nonzero(al > .5); H, W = al.shape; yy, xx = np.mgrid[:H, :W]; ang = (np.arctan2(yy - ys.mean(), xx - xs.mean()) / np.pi * 16).astype(int); o = []; S = []
    for a, b in RING:
        v = {}
        for s in np.unique(ang):
            q, f = ins & (ang == s) & (d >= a) & (d < b), ins & (ang == s) & (d >= FAR[0]) & (d < FAR[1])
            if q.sum() > 12 and f.sum() > 40: v[s] = np.median(lab[q], 0) - np.median(lab[f], 0)
        o.append(np.median(list(v.values()), 0)); S.append(v)
    return np.array(o), S


def halo(img, rk):
    i = ANCHORS[rk]; M = AL.cam(i); p = np.load(WORK / f"pair_{rk}.npz"); o, ins = CK.on_ref_grid(img, M); ins &= p["valid"]; ins[:3] = ins[-3:] = False; al = CK.on_ref_grid(cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0).astype(np.float32) / 255, M, cv2.INTER_LINEAR)[0]
    R = {n: rings(TS.lab(np.clip(v, 0, 1).astype(np.float32)), al, ins) for n, v in (("ours", o), ("photo", p["y"]), ("source", p["x"]))}; s = lambda r: " | ".join("%5.1f %5.1f %5.1f" % tuple(v) for v in r); d = np.maximum(np.abs(R["ours"][0]) - np.abs(R["photo"][0]), 0)      # only what our ring has beyond the photo's own ring
    w = [max(((float(np.linalg.norm(R["ours"][1][k][z] - R["photo"][1][k][z])), z) for z in R["ours"][1][k] if z in R["photo"][1][k]), default=(0, 0)) for k in range(len(RING))]
    print(f"{CK.NAME[rk]} rings (photo px) {RING}: ring beyond the one in the photo {d.max():.1f} Lab units {'PASS' if d.max() <= LIM else 'FAIL'}; worst sector per ring {[(round(a, 1), int(z)) for a, z in w]}"); [print(f"   {n:7s}{s(R[n][0])}") for n in R]


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "crop"
    if d == "mp4":
        from .accept916 import J; from .sheet916 import decoded
        F = [f.astype(np.float32) / 255 for f in decoded([J[1], J[2]])]
    else: F = [load16(WORK / d / f"{ANCHORS[k]:04d}.png") for k in (1, 2)]
    for rk, f in zip((1, 2), F): halo(f, rk)
