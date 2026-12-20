#!/usr/bin/env python3
"""Stage 1+2: vidstab (2-pass) -> 16-bit hqdn3d denoise -> PNG frames + valid-area rects.

The audio track is discarded (-an). Frames are written as 16-bit RGB PNG so the
denoised gradients in dark water survive the later contrast boost without banding.
"""
import json
import subprocess
import sys

import cv2
import numpy as np

from fishgrade.common import *  # noqa

COLOR_IN = "in_range=tv:in_color_matrix=bt709"
SC = "flags=bicubic+accurate_rnd+full_chroma_int"


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def main():
    STAB.mkdir(parents=True, exist_ok=True)
    STAB_FRAMES.mkdir(exist_ok=True)
    VALID_DIR.mkdir(exist_ok=True)
    trf = STAB / "transforms.trf"
    if not trf.exists():
        run(["ffmpeg", "-y", "-v", "error", "-i", INPUT, "-an", "-vf",
             f"vidstabdetect=shakiness=6:accuracy=15:result={trf}", "-f", "null", "-"])
    tr = f"vidstabtransform=input={trf}:smoothing=15:optzoom=0:zoom=0:crop=black:interpol=bicubic"
    if len(list(STAB_FRAMES.glob("*.png"))) < N:
        run(["ffmpeg", "-y", "-v", "error", "-i", INPUT, "-an", "-vf",
             f"{tr},scale={COLOR_IN}:out_range=tv:{SC},format=yuv444p16le,hqdn3d=3:4:6:6,"
             f"scale={COLOR_IN}:out_range=pc:{SC},format=rgb48le",
             "-fps_mode", "passthrough", "-compression_level", "1", "-start_number", "0",
             STAB_FRAMES / "%04d.png"])
    if len(list(VALID_DIR.glob("*.png"))) < N:
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
             f"color=c=white:s={W}x{H}:r={FPS},format=yuv420p", "-vf", f"{tr},format=gray",
             "-frames:v", str(N), "-start_number", "0", VALID_DIR / "%04d.png"])

    # Largest axis-aligned rectangle inside the valid area (convex region): shrink the
    # bbox side that has the most invalid pixels until the border is fully valid.
    rects = []
    for i in range(N):
        m = cv2.imread(str(VALID_DIR / f"{i:04d}.png"), 0) > 250
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
        integ = cv2.integral(m.astype(np.uint8))

        def inv(xa, ya, xb, yb):  # invalid count in the 1-px edge strips
            s = lambda a, b, c, d: integ[d, c] - integ[b, c] - integ[d, a] + integ[b, a]
            return (s(xa, ya, xb, ya + 1) , s(xa, yb - 1, xb, yb), s(xa, ya, xa + 1, yb), s(xb - 1, ya, xb, yb))

        while True:
            top, bot, lef, rig = inv(x0, y0, x1, y1)
            full = (x1 - x0, x1 - x0, y1 - y0, y1 - y0)
            miss = (full[0] - top, full[1] - bot, full[2] - lef, full[3] - rig)
            if max(miss) == 0:
                break
            k = int(np.argmax(miss))
            if k == 0: y0 += 1
            elif k == 1: y1 -= 1
            elif k == 2: x0 += 1
            else: x1 -= 1
        pad = 6  # safety for bicubic edge + hqdn3d temporal mixing at the border
        rects.append([x0 + pad, y0 + pad, x1 - pad, y1 - pad])
    r = np.array(rects)
    (STAB / "valid_rects.json").write_text(json.dumps({"rects": rects}))
    print("valid rect min size", (r[:, 2] - r[:, 0]).min(), "x", (r[:, 3] - r[:, 1]).min(),
          "| common rect", r[:, 0].max(), r[:, 1].max(), r[:, 2].min(), r[:, 3].min())


if __name__ == "__main__":
    sys.exit(main())
