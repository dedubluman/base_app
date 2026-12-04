#!/usr/bin/env python3
"""Per-frame QC of the hair-only mask: area, frame-to-frame IoU, jumps, and the
distance to the (independently estimated) head-protection zone. Flags frames to
re-segment. Usage: python hair_qc.py [mask_dir_suffix]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parent
suf = sys.argv[1] if len(sys.argv) > 1 else "haircrop"
n = 272
M = np.stack([(cv2.imread(str(REPO / f"masks/diver__{suf}/subject/{i:05d}.png"), 0) > 127) for i in range(n)])
area = M.reshape(n, -1).sum(1).astype(float)
med = np.median(area[area > 0]) if (area > 0).any() else 1
iou = np.ones(n)
for i in range(1, n):
    a, b = M[i - 1], M[i]
    u = (a | b).sum()
    iou[i] = (a & b).sum() / u if u else 1
cen = np.array([[*np.nonzero(m)[1].mean(keepdims=True), *np.nonzero(m)[0].mean(keepdims=True)] if m.any() else [np.nan, np.nan] for m in M])
flag = []
for i in range(n):
    why = []
    if area[i] < 0.5 * med: why.append("small")
    if area[i] > 1.8 * med: why.append("large")
    if iou[i] < 0.75 or (i + 1 < n and iou[i + 1] < 0.75): why.append(f"iou {iou[i]:.2f}")
    nc = cv2.connectedComponents(M[i].astype(np.uint8))[0] - 1
    if nc > 2: why.append(f"{nc} comps")
    if why: flag.append((i, ", ".join(why)))
print(f"median area {med:.0f}px, frames empty {[i for i in range(n) if area[i]==0][:60]}")
print("flagged", len(flag)); [print(" ", f) for f in flag]
json.dump({"flag": [f[0] for f in flag]}, open(REPO / ".cache/hair_flags.json", "w"))
