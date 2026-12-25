"""Mask QA over time on the output-size alphas (half size, flow between the pictures themselves): single-picture blinks (solid blobs that neither
flow-warped neighbour has, or that both have), jumps of area, gear flips, agreement with SAM, body-dark areas left outside, arms and stick.
   python -m pipeline.qa916 [--of n] [--min px]   -> work/qa916.json"""
import argparse, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
from . import plan as PL, masks as MK, alpha916 as AL, timemap as TM
OD = AL.OUT; W, H = AL.OW // 2, AL.OH // 2; F = PL.FPS; SLOW = [(0, .55), (3.2, 3.9), (13.8, 16.1), (16.35, 17.35), (17.75, 19.2)]
_c = {}


def get(i):
    if i not in _c:
        a = cv2.imread(str(OD / f"{i:04d}.png"), 0); g = cv2.imread(str(OD / f"{i:04d}_g.png"), 0); y = cv2.imread(str(OD / f"{i:04d}_y.png"), 0)
        if len(_c) > 8: _c.pop(next(iter(_c)))
        _c[i] = None if a is None or y is None or a.max() == 0 else (cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, y)
    return _c[i]


def to(i, j):
    """alpha and gear of picture j on picture i (dense flow of the brightness)"""
    A, B = get(i), get(j); f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(A[2], B[2], None); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); w = lambda m: cv2.remap(m, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return w(B[0]), w(B[1])


def blobs(q, mn, r=2):
    n, _, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_OPEN, MK.ELL(r))); return [(4 * int(st[k, 4]), 2 * int(ce[k, 0]), 2 * int(ce[k, 1])) for k in range(1, n) if 4 * st[k, 4] >= mn]


def one(q):
    i, p, n, mn = q; cv2.setNumThreads(1); c = get(i); info = json.loads((OD / f"{i:04d}.json").read_text()) if (OD / f"{i:04d}.json").exists() else {}; r = dict(area=0 if c is None else 4 * float((c[0] > .5).sum()), iou=info.get("iou"), limb=info.get("limb", []), matte=info.get("matte"))
    if c is None: return i, r
    a, g, _ = c; ys, xs = np.nonzero(a > .5); r["box"] = [2 * int(xs.min()), 2 * int(ys.min()), 2 * int(xs.max()), 2 * int(ys.max())] if len(ys) else None; N = [to(i, j) for j in (p, n) if j is not None and get(j) is not None]
    if len(N) == 2:
        (A, ga), (B, gb) = N; r["extra"] = blobs((a > .6) & (np.maximum(A, B) < .4), mn); r["missing"] = blobs((a < .4) & (np.minimum(A, B) > .6), mn); m = cv2.erode((a > .9).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; r["flip"] = blobs(m & ((g > .6) & (np.maximum(ga, gb) < .4) | (g < .4) & (np.minimum(ga, gb) > .6)), 3 * mn)
    I = lambda A: float(((a > .5) & (A > .5)).sum() / max(((a > .5) | (A > .5)).sum(), 1)); r["flow"] = round(max([I(A) for A, _ in N], default=1.), 3); return i, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--of", type=int, default=4); ap.add_argument("--min", type=int, default=160); a = ap.parse_args(); U = [i for i in PL.used() if (OD / f"{i:04d}.png").exists() and i / F < PL.GONE]; near = lambda i, j: j if j is not None and abs(j - i) <= 5 else None
    J = [(i, near(i, U[k - 1] if k else None), near(i, U[k + 1] if k + 1 < len(U) else None), a.min) for k, i in enumerate(U)]
    with Pool(a.of) as P: R = dict(P.imap(one, J, chunksize=6))
    slow = lambda i: any(x <= i / F <= y for x, y in SLOW); T = lambda i: f"{i} t{i / F:.2f}"; bad = {}
    for k, i in enumerate(U):
        r = R[i]; w = []
        if not r["area"]: w.append("no diver"); bad[i] = w; continue
        if r["iou"] is not None and r["iou"] < (.90 if slow(i) else .80): w.append(f"SAM IoU {r['iou']}")
        if r["limb"] and 3 <= i / F <= 17.3: w.append(f"dark area outside {r['limb'][:3]}")
        for n in ("extra", "missing"):
            if r.get(n): w.append(f"{n} {r[n][:3]}")
        if r.get("flip"): w.append(f"gear flip {r['flip'][:2]}")
        if r["flow"] < (.93 if slow(i) else .85): w.append(f"flow IoU {r['flow']}")
        nb = [R[j]["area"] for j in U[max(0, k - 3):k + 4] if j != i and R[j]["area"] and abs(j - i) < 14]
        if len(nb) > 3 and not .85 < r["area"] / np.median(nb) < 1.18: w.append(f"area x{r['area'] / np.median(nb):.2f}")
        if w: bad[i] = w
    json.dump(dict(rows={str(i): R[i] for i in R}, bad={str(i): bad[i] for i in bad}), open(WORK / "qa916.json", "w")); io = np.array([R[i]["iou"] or 0 for i in U]); s = np.array([slow(i) for i in U])
    print(f"{len(U)} pictures | matte vs SAM IoU slow: median {np.median(io[s]) if s.any() else 0:.3f} min {io[s].min() if s.any() else 0:.3f}, fast: median {np.median(io[~s]) if (~s).any() else 0:.3f} min {io[~s].min() if (~s).any() else 0:.3f} | flagged {len(bad)}: " + ", ".join(f"{n} {sum(any(w.startswith(n) for w in v) for v in bad.values())}" for n in ("no diver", "SAM IoU", "dark area", "extra", "missing", "gear flip", "flow IoU", "area")))
    for i in list(bad)[:70]: print("  ", T(i), "; ".join(bad[i]))
