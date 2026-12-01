#!/usr/bin/env python3
"""Drive SAM 3.1 over the whole clip as overlapping chunks (temporal propagation).

chunk 0 is anchored on a hand-verified keyframe (positive points on body/spots,
negative points on sand/rock). Every later chunk is re-anchored on its first
frame, which lies in the overlap with the previous chunk: positive points are
sampled spread along the previous mask's eroded interior, negatives on a ring
of substrate just outside it. Result: masks/clip__fish/<tag>/obj_1/*.png.
"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[1]
STRIDE, CH, OV = 2, 72, 4   # source-frame stride, chunk length (src frames), overlap (src frames)

def derive_points(m, n_pos=4, n_neg=4):
    m = m.astype(np.uint8)
    k = max(3, int(np.sqrt(m.sum()) * 0.06))
    core = cv2.erode(m, np.ones((k, k), np.uint8))
    if core.sum() < 50: core = m
    dist = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(core)
    pts = [(xs[dist[ys, xs].argmax()], ys[dist[ys, xs].argmax()])]
    for _ in range(n_pos - 1):          # farthest-point sampling spreads points along the body
        d = np.min([(xs - px) ** 2 + (ys - py) ** 2 for px, py in pts], 0)
        j = d.argmax(); pts.append((xs[j], ys[j]))
    r = int(np.sqrt(m.sum()) * 0.35) + 12
    ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) - \
           cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (r - 10) + 1, 2 * (r - 10) + 1)))
    ys, xs = np.nonzero(ring); cx, cy = np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()
    ang = np.arctan2(ys - cy, xs - cx); neg = []
    for a in np.linspace(-np.pi, np.pi, n_neg, endpoint=False) + 0.4:
        j = np.argmin(np.abs(np.angle(np.exp(1j * (ang - a))))); neg.append((xs[j], ys[j]))
    f = lambda L: [f"{int(x)},{int(y)}" for x, y in L]
    return f(pts), f(neg)

def bbox(m, pad=25):
    ys, xs = np.nonzero(m)
    return f"{max(xs.min()-pad,0)},{max(ys.min()-pad,0)},{min(xs.max()+pad,1079)},{min(ys.max()+pad,1919)}"

def run(tag, start, end, prompt_frame, pos, neg, box):
    cmd = [sys.executable, str(REPO / "uwgrade/sam_fish.py"), "--tag", tag, "--frames-dir", str(REPO / "work/frames_enh"), "--box", box, "--start", str(start), "--end", str(end),
           "--stride", str(STRIDE), "--prompt-frame", str(prompt_frame), "--pos", *pos, "--neg", *neg]
    with open(REPO / f"work/sam_{tag}.log", "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)

def last_mask(tag, frame):
    return cv2.imread(str(REPO / f"masks/clip__fish/{tag}/obj_1/{frame:05d}.png"), 0) > 127

if __name__ == "__main__":
    END = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    # chunk 0: anchored on verified keyframe 56
    run("c0", 0, CH, 56, ["545,915", "300,940", "60,955", "330,892", "415,1010", "400,1040"], ["420,1110", "350,1118", "300,830", "650,1010"], "0,880,610,1090")
    start, ci = CH - OV, 1
    prev_tag = "c0"
    while start < END:
        end = min(start + CH, END)
        anchor = start if (start % STRIDE == 0) else start + 1
        am = last_mask(prev_tag, anchor); pos, neg = derive_points(am)
        tag = f"c{ci}"; print("chunk", tag, start, end, "anchor", anchor, pos, neg, flush=True)
        run(tag, start, end, anchor, pos, neg, bbox(am))
        prev_tag, ci, start = tag, ci + 1, end - OV
    print("CHAIN DONE", flush=True)
