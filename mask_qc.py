#!/usr/bin/env python3
"""Per-frame mask QC: temporal IoU, area jumps and boundary-vs-image-edge alignment."""
import cv2, numpy as np, sys, json
stem = sys.argv[1] if len(sys.argv) > 1 else "diver"
part = sys.argv[2] if len(sys.argv) > 2 else "body"
cap = cv2.VideoCapture(f"inputs/{stem}.mov")
rows, prev, pa = [], None, None
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    m = cv2.imread(f"masks/{stem}__{part}/subject/{i:05d}.png", 0)
    if m is None: rows.append(dict(i=i, missing=True)); i += 1; continue
    m = (m > 127).astype(np.uint8)
    Y = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
    g = np.hypot(cv2.Sobel(Y, cv2.CV_32F, 1, 0), cv2.Sobel(Y, cv2.CV_32F, 0, 1))
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    on = g[np.abs(d) <= 1.5].mean(); off = g[(np.abs(d) >= 5) & (np.abs(d) <= 8)].mean()
    best = int(np.argmax([g[(d >= b - .5) & (d < b + .5)].mean() for b in range(-6, 7)])) - 6
    iou = (m & prev).sum() / max((m | prev).sum(), 1) if prev is not None else 1.0
    jump = m.sum() / max(pa, 1) if pa else 1.0
    rows.append(dict(i=i, iou=round(float(iou), 3), area_ratio=round(float(jump), 3),
                     edge_ratio=round(float(on / max(off, 1e-3)), 2), edge_offset_px=best))
    prev, pa = m, m.sum(); i += 1
r = [x for x in rows if "iou" in x]
print(f"{part}: {len(rows)} frames, missing {sum('missing' in x for x in rows)}")
print("min IoU", min(x['iou'] for x in r), "| area ratio range", min(x['area_ratio'] for x in r), max(x['area_ratio'] for x in r))
print("edge ratio min/median", min(x['edge_ratio'] for x in r), float(np.median([x['edge_ratio'] for x in r])))
bad = [x for x in r if x['iou'] < 0.88 or not .85 < x['area_ratio'] < 1.18 or x['edge_ratio'] < 2.0 or abs(x['edge_offset_px']) > 2]
print("flagged frames:", [(x['i'], x['edge_ratio'], x['edge_offset_px']) for x in bad][:40], "count", len(bad))
json.dump(rows, open(f"masks/{stem}__{part}_qc.json", "w"))
