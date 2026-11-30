#!/usr/bin/env python3
"""Flag frames whose blended SAM person mask is inconsistent with its neighbours.

A frame is suspect when, after motion-compensating the previous / next frame's
mask onto it (DIS flow, forward-backward gated), the IoU drops below a
threshold, or its area is far from the median of its +-3 neighbours (tracker
drop-outs show up as a collapse of the area / shredded edges). Also flags
frames whose mask has many small holes (speckle).

    python find_suspects.py a:b   ->  WORK/suspects.json
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa

RAW = WORK / "raw"


def load(i, H, W):
    m = cv2.imread(str(RAW / "person" / f"{i:05d}.png"), 0)
    return np.zeros((H, W), np.float32) if m is None else m.astype(np.float32) / 255


def iou(a, b, c):
    a, b = a >= 0.5, b >= 0.5
    u = ((a | b) & (c > 0.5)).sum()
    return float(((a & b) & (c > 0.5)).sum() / u) if u else 1.0


def holes_frac(m):
    b = (m >= 0.5).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(1 - b, connectivity=8)
    H, W = b.shape
    small = sum(st[i, cv2.CC_STAT_AREA] for i in range(1, n)
                if st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < W and st[i, 1] + st[i, 3] < H and st[i, cv2.CC_STAT_AREA] < 0.01 * max(1, b.sum()))
    return small / max(1, b.sum())


def roughness(m):
    b = (m >= 0.5).astype(np.uint8)
    cs, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return per / np.sqrt(max(1.0, float(b.sum())))


def main():
    """Flow-free criteria (flow breaks down in the fast zoom into the camera):
      area   : log-area residual vs keyframe interpolation differs from its neighbours' median by > 0.30
      rough  : perimeter / sqrt(area) > 1.35 x median of the +-4 neighbours (shredded edges)
      holes  : small enclosed holes > 1 % of the mask (speckle)"""
    lo, hi = map(int, sys.argv[1].split(":")) if len(sys.argv) > 1 else (148, 293)
    H, W = 1078, 1232
    P = {i: load(i, H, W) for i in range(lo, hi + 1)}
    area = {i: float((P[i] >= 0.5).sum()) for i in P}
    kfs = sorted(k for k in json.loads((WORK / "keyframes.json").read_text()) if lo <= k <= hi)
    rough = {i: roughness(P[i]) for i in P}
    # residual of log-area against the keyframe interpolation (keyframe detector masks are drawn slightly
    # differently from tracked ones, so the baseline is a constant offset -> judge frames against their neighbours)
    res = {}
    for t in range(lo, hi + 1):
        ka = max((k for k in kfs if k <= t), default=None)
        kb = min((k for k in kfs if k >= t), default=None)
        if ka is None or kb is None or area[ka] <= 0 or area[kb] <= 0 or area[t] <= 0:
            continue
        w = 0.0 if kb == ka else (t - ka) / (kb - ka)
        res[t] = float(np.log(area[t]) - ((1 - w) * np.log(area[ka]) + w * np.log(area[kb])))
    rows = {}
    for t in range(lo, hi + 1):
        if t in kfs or t not in res:
            continue
        nbr = [res[j] for j in range(t - 4, t + 5) if j != t and j in res and j not in kfs]
        anom = abs(res[t] - float(np.median(nbr))) if nbr else 0.0
        nb = [rough[j] for j in range(max(lo, t - 4), min(hi, t + 4) + 1) if j != t]
        rr = rough[t] / np.median(nb)
        hf = holes_frac(P[t])
        rows[t] = {"area_dev": float(anom), "rough": float(rr), "holes": hf,
                   "suspect": bool(anom > 0.30 or rr > 1.35 or hf > 0.01)}
    sus = [t for t, r in rows.items() if r["suspect"]]
    print(f"{len(sus)}/{len(rows)} suspect frames: {sus}")
    for t in sus:
        r = rows[t]
        print(f"  {t}: area_dev {r['area_dev']:.2f} rough {r['rough']:.2f} holes {r['holes']:.3f}")
    (WORK / "suspects.json").write_text(json.dumps({"suspects": sus, "scores": {str(k): v for k, v in rows.items()}}, indent=1))


if __name__ == "__main__":
    main()
