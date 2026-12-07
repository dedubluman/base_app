#!/usr/bin/env python3
"""v4 render QC on the decoded frames: flicker, clipping, crushed shadows, skin-hue stability,
face-zone identity against the global-only render. Usage: python qc_v4.py <frames_dir> [nolocal_dir]
Set QC_NATIVE=1 for the native-size (source resolution, uncropped) frames."""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parent
fd = Path(sys.argv[1]); nd = Path(sys.argv[2]) if len(sys.argv) > 2 else None
NAT = os.environ.get("QC_NATIVE") == "1"
meta = json.loads((REPO / (".cache/reframe_native.json" if NAT else ".cache/reframe.json")).read_text()); sc = meta["scale"]; ch = meta["ch"]
OW, OH = (1232, 1078) if NAT else (1920, 1080)
n = 272
def mask_out(part, i):
    m = cv2.imread(str(REPO / f"masks/diver__{part}/subject/{i:05d}.png"), 0)
    if m is None: return None
    y0 = int(round(meta["y0"][i]))
    return cv2.resize(m[y0:y0 + ch], (OW, OH), interpolation=cv2.INTER_NEAREST) > 127
prev = None; flick = []; clip = []; crush = []; hue = []
for i in range(n):
    im = cv2.imread(str(fd / f"{i:05d}.png"))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s = cv2.resize(g, (480, 270 if not NAT else 420), interpolation=cv2.INTER_AREA)
    if prev is not None: flick.append(float(np.abs(s - prev).mean()))
    prev = s
    clip.append(float((im.max(2) >= 252).mean()))
    crush.append(float((g <= 4).mean()))
    t = mask_out("torso", i)
    if t is not None and t.sum() > 2000:
        c = im[t][:, ::-1].astype(np.float32).mean(0); hsv = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2HSV)[0, 0]
        hue.append((float(hsv[0]) * 2, float(hsv[1]) / 255, float(hsv[2]) / 255))
flick = np.array(flick); hue = np.array(hue)
print(f"frames {n}  flicker mean {flick.mean():.2f} max {flick.max():.2f} (0-255 luma, frame-to-frame)")
print(f"clipped px (>=252) mean {np.mean(clip)*100:.3f}% max {np.max(clip)*100:.3f}% ; crushed (<=4) mean {np.mean(crush)*100:.2f}% max {np.max(crush)*100:.2f}%")
print(f"torso hue deg mean {hue[:,0].mean():.1f} sd {hue[:,0].std():.1f} range {hue[:,0].min():.0f}-{hue[:,0].max():.0f}; sat mean {hue[:,1].mean():.2f} range {hue[:,1].min():.2f}-{hue[:,1].max():.2f}; val mean {hue[:,2].mean():.2f} max {hue[:,2].max():.2f}")
if nd:
    head = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    worst = []
    for p in sorted(nd.glob("*.png")):
        i = int(p.stem); a = cv2.imread(str(p)).astype(np.int16); b = cv2.imread(str(fd / p.name)).astype(np.int16)
        y0 = int(round(meta["y0"][i]))
        z = cv2.imread(str(REPO / ".cache/head_zone_v4" / f"{i:05d}.png"), 0)
        z = cv2.resize(z[y0:y0 + ch], (OW, OH), interpolation=cv2.INTER_NEAREST) > 127
        z = cv2.erode(z.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        d = np.abs(a - b).max(2)[z]
        worst.append((i, float(d.mean()), int(d.max()), int(z.sum())))
    print("face-zone identity vs global-only render (mean abs / max diff, 0-255, dither tolerance <=2):")
    for w in worst: print("  frame %3d  mean %.3f  max %d  (%d px)" % w)
