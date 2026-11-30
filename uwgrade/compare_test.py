#!/usr/bin/env python3
"""Verification sheet for one test frame: old vs new mask, soft alpha, fin zoom, graded result."""
import sys, pickle
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from matte import refine_alpha
from grade import Look

F = int(sys.argv[1]) if len(sys.argv) > 1 else 56
OLD, NEW = sys.argv[2:4] if len(sys.argv) > 3 else ("t56p", "t56e")
look = pickle.load(open("uwgrade/look.pkl", "rb"))
import json
EG = json.load(open("work/exposure.json"))["gain"][F]
bgr = cv2.imread(f"work/frames/{F:05d}.jpg"); rgb = np.clip(bgr[..., ::-1].astype(np.float32) / 255 * EG, 0, 1)   # exposure-normalised input
mold = cv2.imread(f"masks/clip__fish/{OLD}/obj_1/{F:05d}.png", 0) > 127
mnew = cv2.imread(f"masks/clip__fish/{NEW}/obj_1/{F:05d}.png", 0) > 127
alpha = refine_alpha(mnew, bgr)
g_full = look.apply(rgb, alpha); g_bg = look.apply(rgb, None)
graded = (g_full[..., ::-1] * 255).round().astype(np.uint8)
cv2.imwrite(f"work/graded_frame{F}.png", graded)

y0, y1, x0, x1 = 700, 1250, 0, 900
def crop(im): return im[y0:y1, x0:x1].copy()
def contours(im, m, col, t=2):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, c, -1, col, t)

# A: old (red) vs new SAM mask (green) on the CLAHE input SAM actually saw + original
A = crop(bgr); contours(A, mold[y0:y1, x0:x1] if False else mold, (0, 0, 255)) if False else None
A = bgr.copy(); contours(A, mold, (0, 0, 255), 2); contours(A, mnew, (0, 255, 0), 2); A = crop(A)
# B: alpha matte; fin zone marked
B = crop(cv2.cvtColor((alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
fx0, fx1, fy0, fy1 = 330, 530, 940, 1110
cv2.rectangle(B, (fx0 - x0, fy0 - y0), (fx1 - x0, fy1 - y0), (0, 200, 255), 2)
C = crop(bgr); D = crop(graded)
def lab(im, t):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(im, t, (8, 22), 0, 0.65, (255, 255, 255), 2); return im
top = np.hstack([lab(A, "mask: OLD (red) vs NEW box+points+CLAHE (green)"), lab(B, "refined alpha (close->guided->3px feather)")])
mid = np.hstack([lab(C, "original ungraded"), lab(D, "graded (subject warm / env navy-teal)")])
z = lambda im, a: cv2.resize(im[fy0:fy1, fx0:fx1], None, fx=a, fy=a, interpolation=cv2.INTER_CUBIC)
zoom = np.hstack([z(bgr, 3.3), z(graded, 3.3), z(cv2.cvtColor((alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), 3.3)])
zoom = cv2.resize(zoom, (top.shape[1], int(zoom.shape[0] * top.shape[1] / zoom.shape[1])))
sheet = np.vstack([top, mid, lab(zoom, "pectoral-fin zoom 3.3x : original | graded | alpha")])
cv2.imwrite(f"work/compare_frame{F}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

# ---- numbers ----
print(f"mask area old {mold.sum()} -> new {mnew.sum()} (+{100*(mnew.sum()/mold.sum()-1):.1f}%)")
for name, (x, y) in {"pectoral fin": (415, 1010), "pectoral fin low": (400, 1040), "head": (545, 915), "mid body": (300, 940), "sand under fin": (420, 1110)}.items():
    print(f"  alpha @ {name:16s} ({x},{y}): old mask {int(mold[y, x])}  new alpha {alpha[y, x]:.2f}")
# edge softness: width (px) of the 0.05<alpha<0.95 band relative to perimeter
band = ((alpha > .05) & (alpha < .95)).sum(); per = sum(len(c) for c in cv2.findContours(mnew.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
print(f"edge transition width ~{band/per:.1f}px (binary mask = 0px)")
# jaggedness: perimeter of raw mask vs alpha=0.5 iso-contour
iso = (alpha > .5).astype(np.uint8)
pr = lambda m: sum(cv2.arcLength(c, True) for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
print(f"contour length raw {pr(mnew.astype(np.uint8)):.0f}px  refined {pr(iso):.0f}px (shorter = less jagged)")
# seam check: gradient of the correction ratio subject-blend / bg-only, across the matte boundary
ratio = (g_full.mean(-1) + 0.05) / (g_bg.mean(-1) + 0.05)
gm = np.hypot(*np.gradient(cv2.GaussianBlur(ratio, (0, 0), 1)))
edge = (alpha > .05) & (alpha < .95)
print(f"seam check: max |grad(correction ratio)| on matte edge {gm[edge].max():.4f}, mean {gm[edge].mean():.4f} (per px; <0.02 = invisible)")
