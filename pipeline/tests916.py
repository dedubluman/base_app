"""Mask acceptance on every used source frame against the clean plate:
 missed limb: outside his alpha, within 400 px of him, after a 3 px opening: connected areas >= 150 px more than 3 L* brighter or 6 L* darker than the plate (drifting particles listed apart)
 spill:       outer 5 px of the alpha, plate known: share of pixels within 2 Lab units of the plate that SAM's part masks do not call skin (limit 20 %)
   python -m pipeline.tests916 --of n [--frames ..]      -> work/tests916.json"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, edge as ED, reprompt as RP
from .bglook import lab


def one(i):
    cv2.setNumThreads(1); al = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0).astype(np.float32) / 255; P, known = ED.plate_rgb(i); I = lab(cv2.GaussianBlur(load16(WORK / "roi" / f"{i:04d}.png"), (0, 0), .8)); p = lab(cv2.GaussianBlur(P, (0, 0), .8)); r = PL.roi(i); D = I - p; m = al > .5; R = dict(limb=[], particles=0, spill=0.0)
    dist = cv2.distanceTransform((al <= .05).astype(np.uint8), cv2.DIST_L2, 5); zone = (dist > 2) & (dist < 400) & (cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); d = D[..., 0]
    for nm, q in (("bright", (d > 3) & zone), ("dark", (d < -6) & zone)):
        q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(3)); c, lb, st, ce = cv2.connectedComponentsWithStats(q)
        for k in range(1, c):
            if st[k, 4] < 150: continue
            near = float(dist[lb == k].min()); rec = (nm, int(st[k, 4]), int(ce[k, 0] + r[0]), int(ce[k, 1] + r[1]), round(near), round(float(np.median(d[lb == k])), 1))
            if near > 30 and st[k, 4] < 900: R["particles"] += 1                                    # free-floating speck, not joined to him
            else: R["limb"].append(rec)
    if R["limb"] or R["particles"]: pcs = [v for v in RP.find(i, al)[0] if v["limb"]]      # which of them are his: sharp edge or SAM part (the glow of the white shorts and soft shadows have none)
    else: pcs = []
    R["true"] = [q for q in R["limb"] if any(v["box"][0] - 6 <= q[2] <= v["box"][2] + 6 and v["box"][1] - 6 <= q[3] <= v["box"][3] + 6 for v in pcs)]
    din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); rim = m & (din <= 5) & known; sk, sc = MK.parts(i)["skin"]; skin = (sk > .5) if sk is not None and len(np.atleast_1d(sc)) else np.zeros_like(m); same = np.sqrt((D ** 2).sum(-1)) < 2; R["spill"] = float((rim & same & ~skin).sum() / max(rim.sum(), 1)); R["spill_all"] = float((rim & same).sum() / max(rim.sum(), 1)); R["rim_known"] = float(rim.sum() / max((m & (din <= 5)).sum(), 1))
    sm = MK.sam_mask(i) > .5; R["iou"] = float((sm & m).sum() / max((sm | m).sum(), 1)); return i, R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--of", type=int, default=4); ap.add_argument("--frames"); a = ap.parse_args(); fr = [int(v) for v in a.frames.split(",")] if a.frames else PL.used()
    with Pool(a.of) as Q: R = dict(Q.imap_unordered(one, fr, chunksize=2))
    json.dump({str(i): R[i] for i in sorted(R)}, open(WORK / "tests916.json", "w")); from .qa_masks import SLOW
    slow = lambda i: any(x <= i / PL.FPS <= y for x, y in SLOW); bad = [i for i in sorted(R) if R[i]["limb"]]; real = [i for i in sorted(R) if R[i]["true"]]; sp = [i for i in sorted(R) if R[i]["spill"] >= .2]; io = [i for i in sorted(R) if R[i]["iou"] < (.9 if slow(i) else .8)]
    print(f"{len(R)} frames | missed-limb flags {len(bad)}, of these limbs (sharp edge) {len(real)}, only glow / soft shadow {len(bad) - len(real)} | spill >= 20 %: {len(sp)} (median {np.median([R[i]['spill'] for i in R]):.3f}, max {max(R[i]['spill'] for i in R):.3f}; rim with known plate {np.median([R[i]['rim_known'] for i in R]):.2f}) | matte-SAM IoU median {np.median([R[i]['iou'] for i in R]):.3f} min {min(R[i]['iou'] for i in R):.3f}, below limit {len(io)} | particles {sum(R[i]['particles'] for i in R)}")
    for i in real[:40]: print("  limb", i, f"t{i / PL.FPS:.2f}", R[i]["true"][:4])
    print("  glow:", " ".join(f"{i}({max(q[1] for q in R[i]['limb'])}px,{max(R[i]['limb'], key=lambda q: q[1])[5]:+.0f})" for i in bad if i not in real))
    for i in sp[:20]: print("  spill", i, round(R[i]["spill"], 2))
    if io: print("  IoU", [(i, round(R[i]["iou"], 2)) for i in io][:20])
