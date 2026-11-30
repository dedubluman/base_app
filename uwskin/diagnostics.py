#!/usr/bin/env python3
"""Diagnostic JPEG sheets for the final video (mask overlays, before/after, reference match, timeline)."""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa

OUT = OUT_DIR / "diver_graded_1080p.mp4"
D = OUT_DIR / "diagnostics"; D.mkdir(exist_ok=True)


def grab(ids):
    sel = "+".join(f"eq(n\\,{i})" for i in ids)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(OUT), "-vf", f"select='{sel}',crop=1234:1080:343:0,scale=1232:1078,format=bgr24",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 1078, 1232, 3)
    return {i: fr[k] for k, i in enumerate(sorted(ids))}


def label(t, s):
    cv2.putText(t, s, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); return t


def sheet(tiles, cols, path):
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.concatenate([np.concatenate(tiles[r*cols:(r+1)*cols], 1) for r in range(len(tiles)//cols)], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])


# 1. mask overlay: stabilised skin alpha on the SOURCE frame (crop on the diver)
ids = [152, 164, 176, 188, 200, 212, 224, 236, 248, 260, 272, 284]
tiles = []
for i in ids:
    img = cv2.imread(str(frame_path(i))).astype(np.float32)
    al = cv2.imread(str(WORK/"masks"/"skin_alpha"/f"{i:05d}.png"), 0).astype(np.float32)/255
    ov = img*(1-0.55*al[..., None]) + 0.55*al[..., None]*np.array([140, 40, 255], np.float32)
    cs, _ = cv2.findContours((al >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    o8 = ov.astype(np.uint8); cv2.drawContours(o8, cs, -1, (0, 255, 255), 1)
    pm = cv2.imread(str(WORK/"masks"/"person"/f"{i:05d}.png"), 0) > 127; ys, xs = np.nonzero(pm); pad = 40
    y0, y1, x0, x1 = max(0, ys.min()-pad), min(1078, ys.max()+pad), max(0, xs.min()-pad), min(1232, xs.max()+pad)
    c = o8[y0:y1, x0:x1]; sc = 420/max(c.shape[:2]); c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    t = np.zeros((420, 420, 3), np.uint8); t[:c.shape[0], :c.shape[1]] = c; tiles.append(label(t, f"frame {i}"))
sheet(tiles, 4, D / "01_skin_mask_overlay.jpg")

# 2. before / after
ids2 = [152, 172, 186, 210, 250, 285]; g = grab(ids2); tiles = []
for i in ids2:
    a = cv2.imread(str(frame_path(i))); b = g[i]
    t = np.concatenate([cv2.resize(a, (520, 455)), cv2.resize(b, (520, 455))], 1); tiles.append(label(t, f"frame {i}: source | graded"))
sheet(tiles, 2, D / "02_before_after.jpg")

# 3. reference match (source | output | graded reference)
meta = json.loads((WORK/"ref_match.json").read_text()); pairs = [(210, meta["0"]["graded"]), (172, meta["1"]["graded"]), (meta["2"]["graded_frame"], meta["2"]["graded"])]
g = grab([p[0] for p in pairs]); tiles = []
for f, gn in pairs:
    ref = cv2.resize(cv2.imread(str(UPLOADS/gn)), (1232, 1078), interpolation=cv2.INTER_AREA)
    t = np.concatenate([cv2.resize(x, (400, 350)) for x in (cv2.imread(str(frame_path(f))), g[f], ref)], 1); tiles.append(label(t, f"frame {f}: source | OUTPUT | your graded reference"))
sheet(tiles, 1, D / "03_reference_match.jpg")

# 4. timeline of the output
ids4 = list(range(0, 294, 14))[:21]; g = grab(ids4); tiles = []
for i in ids4:
    tiles.append(label(cv2.resize(g[i], (300, 263)), str(i)))
sheet(tiles, 7, D / "04_output_timeline.jpg")
print("wrote", sorted(p.name for p in D.iterdir()))
