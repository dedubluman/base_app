"""QA of the SAM answers over time, before the matte is seeded with them (530x464 full-frame canvas): blobs that neither flow-warped neighbour has, or that
both have and this picture lost, jumps of area, disagreement of the three answers, missing stick.
   python -m pipeline.sam_qa [--of n]   -> work/sam_qa.json {picture: {on: points he lost, off: points beside him, ...}} (source px), read by sam_fix"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK
W, H = 530, 464; S = PL.FW / W; MIN = 24
_c = {}


def canvas(m, cb):
    X, Y = np.meshgrid((np.arange(W, dtype=np.float32) + .5) * S, (np.arange(H, dtype=np.float32) + .5) * S); u, v = (X - cb[0]) * 288 / (cb[2] - cb[0]) - .5, (Y - cb[1]) * 288 / (cb[3] - cb[1]) - .5
    return np.where((u > -1) & (u < 288) & (v > -1) & (v < 288), cv2.remap(m.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0)


def get(i):
    if i not in _c:
        if len(_c) > 10: _c.pop(next(iter(_c)))
        f = WORK / "sam" / f"{i:04d}.npz"; z = MK.load(i) if f.exists() else {}
        if "det" not in z: _c[i] = None
        else: g = cv2.resize(np.sqrt(np.clip(luma(np.load(WORK / "px" / f"{i:04d}.npy").astype(np.float32)), 0, 1)), (W, H), interpolation=cv2.INTER_AREA); m = canvas(MK.combine(z), z["cb"]); n, lab = cv2.connectedComponents((canvas(z[f"p{MK.STK}"].astype(np.float32) / 255, z["cb"]) > .3).astype(np.uint8)); on = np.unique(lab[int(.7 * H):]); st = cv2.dilate((np.isin(lab, on[on > 0])).astype(np.uint8), MK.ELL(2)) > 0; b = cv2.dilate((np.median(np.stack([canvas(z[k].astype(np.float32) / 255, z["cb"]) for k in ("det", "ref", "un")]), 0) > .5).astype(np.uint8), MK.ELL(2)) > 0; _c[i] = np.where(st & ~b, 0, m), (g * 255).astype(np.uint8), z        # the stick alone (whatever reaches down to the bottom) is fitted as a tube, it is not judged here
    return _c[i]


def warped(i, j):
    """mask of picture j moved onto picture i"""
    A, B = get(i), get(j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A[1], B[1], None); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); return cv2.remap(B[0], X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


iou = lambda a, b: float(((a > .5) & (b > .5)).sum() / max(((a > .5) | (b > .5)).sum(), 1))


def spots(q, n=3):
    """most interior points of the biggest blobs (source px) with their areas"""
    q = cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(1)); c, lab, st, _ = cv2.connectedComponentsWithStats(q); o = []
    for k in sorted(range(1, c), key=lambda k: -st[k, 4])[:n]:
        if st[k, 4] >= MIN: d = cv2.distanceTransform(np.pad((lab == k).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; y, x = np.unravel_index(int(d.argmax()), d.shape); o.append((round((x + .5) * S), round((y + .5) * S), int(st[k, 4])))
    return o


def one(q):
    i, N = q; cv2.setNumThreads(1); c = get(i)
    if c is None: return i, dict(area=0)
    m, _, z = c; o = dict(area=int((m > .5).sum()), score=round(float(z["score"]), 2), agree=round(min(iou(z[a].astype(np.float32) / 255, z[b].astype(np.float32) / 255) for a, b in (("det", "ref"), ("det", "un"), ("ref", "un"))), 3), stick=round(float(max(z[f"s{MK.STK}"].tolist(), default=0)), 2)); w = [warped(i, j) for j in N if get(j) is not None]
    if w: o["flow"] = round(max(iou(m, v) for v in w), 3)
    if len(w) == 2: o["off"] = spots((m > .5) & (np.maximum(*w) < .35)); o["on"] = spots((m < .5) & (np.minimum(*w) > .65))
    return i, o


def neighbours(i, U, k=1, far=8): p = U.index(i); return [j for j in U[max(p - k, 0):p][::-1] + U[p + 1:p + 1 + k] if abs(j - i) <= far]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--of", type=int, default=4); a = ap.parse_args(); U = [i for i in PL.used() if (WORK / "sam" / f"{i:04d}.npz").exists() and i / PL.FPS < PL.GONE]; MK.scores()
    with Pool(a.of) as P: R = dict(P.imap(one, [(i, neighbours(i, U)) for i in U], chunksize=8))
    bad = {}
    for k, i in enumerate(U):
        r = R[i]; w = []; nb = [R[j]["area"] for j in neighbours(i, U, 3, 14) if R[j]["area"]]
        if not r["area"]: w.append("no answer")
        else:
            for n, s in (("off", "extra"), ("on", "lost")):
                if r.get(n): w.append(f"{s} {r[n]}")
            if len(nb) > 3 and not .87 < r["area"] / np.median(nb) < 1.15: w.append(f"area x{r['area'] / np.median(nb):.2f}")
            if r["stick"] < .3: w.append(f"stick {r['stick']}")
            if r["agree"] < .6: w.append(f"answers agree only {r['agree']}")
        if w: bad[i] = w
    json.dump({str(i): R[i] for i in bad}, open(WORK / "sam_qa.json", "w")); f = np.array([R[i].get("flow", 1) for i in U]); print(f"{len(U)} pictures | IoU with the better flow-warped neighbour: median {np.median(f):.3f}, p5 {np.percentile(f, 5):.3f} | flagged {len(bad)}")
    for i in bad: print("  ", i, f"t{i / PL.FPS:.2f}", f"flow {R[i].get('flow')}", "; ".join(bad[i]))
