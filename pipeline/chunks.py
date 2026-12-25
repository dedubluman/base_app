"""Solid body parts that a confident SAM part mask of the frame contains but the final alpha lacks (glossy fin blades, a hazy shin).
Thin rims are ignored (opening), so nothing is painted onto the water around him.
   python -m pipeline.chunks --scan k n        report only
   python -m pipeline.chunks --apply k n       add them to work/alpha (backup in work/alpha_matte)"""
import argparse, json, shutil
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK
NEED = dict(fin=.5, skin=.45, shorts=.6, hair=.6)


def missing(i):
    """(alpha, {part: mask of the solid missing chunk})"""
    al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; O = {}
    if (al > .5).sum() < 3000: return al, O
    z = MK.load(i); P = MK.parts(i, z); ys, xs = np.nonzero(al > .5); size = max(np.ptp(ys), np.ptp(xs)); r = max(3, int(round(.0075 * size))); near = cv2.dilate((al > .5).astype(np.uint8), MK.ELL(int(.02 * size) + 2)) > 0; votes = np.maximum(np.maximum(z["det"], z["ref"]), z.get("un", z["ref"]))
    for n, thr in NEED.items():
        m, sc = P[n]
        if m is None or not len(np.atleast_1d(sc)) or np.max(sc) < thr or (n != "skin" and i < 13.8 * PL.FPS): continue        # on the sand: loose fin, and his shadow reads as shorts
        if n == "skin": m = m * (MK.to_roi(votes, z["cb"], i) > .35)                                            # skin only where at least one person mask agrees
        q = ((m > .55) & (al < .5)).astype(np.uint8); q = cv2.morphologyEx(q, cv2.MORPH_OPEN, MK.ELL(r)); c, lab, st, _ = cv2.connectedComponentsWithStats(q); keep = np.zeros_like(q)
        for k in range(1, c):
            if st[k, 4] > 3 * np.pi * r * r and (near & (lab == k)).sum() > .15 * st[k, 4]: keep[lab == k] = 1
        if keep.any(): O[n] = keep
    return al, O


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scan", nargs=2, type=int); ap.add_argument("--apply", nargs=2, type=int); a = ap.parse_args(); k, n = a.scan or a.apply; cv2.setNumThreads(1); R = {}
    for i in PL.used()[k::n]:
        al, O = missing(i)
        if not O: continue
        R[i] = {p: int(m.sum()) for p, m in O.items()}
        if a.apply:
            src = WORK / "alpha" / f"{i:04d}.png"; bk = WORK / "alpha_matte" / src.name; bk.parent.mkdir(exist_ok=True)
            if not bk.exists(): shutil.copy(src, bk)
            g = luma(load16(WORK / "roi" / f"{i:04d}.png")).astype(np.float32); m = np.maximum.reduce([v for v in O.values()]).astype(np.uint8); m = cv2.dilate(m, MK.ELL(2)).astype(np.float32); f = np.clip(guided_filter(g, cv2.GaussianBlur(m, (0, 0), 1.0), 3, 2e-4), 0, 1); cv2.imwrite(str(src), (np.maximum(al, f) * 255 + .5).astype(np.uint8))
    (WORK / f"chunks_{k}.json").write_text(json.dumps(R)); print("chunks", k, len(R), "frames")
