#!/usr/bin/env python3
"""SAM masks (every 3rd frame) -> one binary mask per frame, drift-free.

1. gather SAM masks from the chained chunks (later chunk wins past the overlap midpoint)
2. in-between frames: optical-flow (Farneback, ROI, half-res) warp of the two
   neighbouring SAM masks into the frame, distance-weighted blend
3. temporal stabilisation: [.25 .5 .25] soft average over neighbouring frames, re-threshold
4. QC log: area jumps, centroid jumps, flow-consistency IoU -> work/mask_report.json
"""
import glob, json, os, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[1]; os.chdir(REPO)
N, OUT = 367, Path("masks/clip__fish/final"); OUT.mkdir(parents=True, exist_ok=True)

def gather():
    M = {}
    for t in sorted(glob.glob("masks/clip__fish/c[0-9]/obj_1")):
        for p in glob.glob(t + "/*.png"):
            f = int(Path(p).stem); M[f] = p        # later chunks overwrite the overlap
    for p in glob.glob("masks/clip__fish/ra/obj_1/*.png"):   # re-anchored on verified keyframe 261 (chain drifted 231-237)
        f = int(Path(p).stem)
        if 228 <= f <= 264: M[f] = p
    return {f: cv2.imread(p, 0) > 127 for f, p in sorted(M.items())}

def gray(f): return cv2.imread(f"work/frames/{f:05d}.jpg", cv2.IMREAD_GRAYSCALE)

def warp_mask(mask_src, f_dst, f_src, margin=90):
    """warp mask of frame f_src into frame f_dst using flow computed on an ROI."""
    ys, xs = np.nonzero(mask_src)
    if len(ys) == 0: return np.zeros(mask_src.shape, np.float32)
    H, W = mask_src.shape
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, H); x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, W)
    gd, gs = gray(f_dst)[y0:y1, x0:x1], gray(f_src)[y0:y1, x0:x1]
    sm = lambda g: cv2.resize(cv2.GaussianBlur(g, (0, 0), 1.2), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(sm(gd), sm(gs), None, 0.5, 4, 25, 4, 7, 1.5, 0) * 2
    flow = cv2.resize(flow, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    gx, gy = np.meshgrid(np.arange(x1 - x0), np.arange(y1 - y0))
    w = cv2.remap(mask_src[y0:y1, x0:x1].astype(np.float32), (gx + flow[..., 0]).astype(np.float32), (gy + flow[..., 1]).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out = np.zeros((H, W), np.float32); out[y0:y1, x0:x1] = w; return out

def iou(a, b):
    u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum() / u) if u else 1.0

def main():
    S = gather(); keys = sorted(S); last = keys[-1]
    soft = {}
    for f in range(N):
        if f in S: soft[f] = S[f].astype(np.float32); continue
        a = max([k for k in keys if k < f], default=None); b = min([k for k in keys if k > f], default=None)
        if a is None: soft[f] = warp_mask(S[b], f, b)
        elif b is None: soft[f] = S[a].astype(np.float32) if f - a > 6 else warp_mask(S[a], f, a)
        else:
            wa = (b - f) / (b - a)
            soft[f] = wa * warp_mask(S[a], f, a) + (1 - wa) * warp_mask(S[b], f, b)
    # flow-consistency QC on SAM-to-SAM neighbours (drift check)
    rep = {"sam_frames": len(keys), "low_confidence": [], "flow_iou": []}
    for a, b in zip(keys[:-1], keys[1:]):
        if b - a > 6: continue
        i = iou(warp_mask(S[a], b, a) > .5, S[b]); rep["flow_iou"].append(round(i, 3))
        ar = S[b].sum() / max(S[a].sum(), 1)
        ca = np.array(np.nonzero(S[a])).mean(1); cb = np.array(np.nonzero(S[b])).mean(1)
        cj = float(np.hypot(*(ca - cb)))
        why = []
        if i < 0.80: why.append(f"flow IoU {i:.2f}")
        if ar < .75 or ar > 1.33: why.append(f"area x{ar:.2f}")
        if cj > 45: why.append(f"centroid jump {cj:.0f}px")
        if why: rep["low_confidence"].append({"frames": [a, b], "reasons": why})
    # temporal stabilisation
    areas = []
    for f in range(N):
        prev, nxt = soft[max(f - 1, 0)], soft[min(f + 1, N - 1)]
        m = (0.25 * prev + 0.5 * soft[f] + 0.25 * nxt) > 0.5
        cv2.imwrite(str(OUT / f"{f:05d}.png"), m.astype(np.uint8) * 255); areas.append(int(m.sum()))
    rep["areas"] = areas; rep["last_sam_frame"] = last
    rep["mean_flow_iou"] = float(np.mean(rep["flow_iou"])); rep["min_flow_iou"] = float(np.min(rep["flow_iou"]))
    json.dump(rep, open("work/mask_report.json", "w"), indent=1)
    print("masks written:", len(areas), "| mean flow IoU %.3f min %.3f" % (rep["mean_flow_iou"], rep["min_flow_iou"]))
    print("low-confidence intervals:", json.dumps(rep["low_confidence"]))

if __name__ == "__main__":
    main()
