#!/usr/bin/env python3
"""Render the graded clip: original frames -> exposure norm -> matte -> look -> H.264.

Output: 1080x1920 (source aspect, portrait 1080p), libx264, yuv420p, source frame rate, source AAC audio.
"""
import json, os, pickle, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[1]; os.chdir(REPO); sys.path.insert(0, str(REPO / "uwgrade"))
from matte import refine_alpha
import grade  # noqa: needed for pickle
N = 367; FADE0, FADE1 = 290, 306      # subject weight fades out as the fish leaves the shot (SAM track ends at 297)
look = pickle.load(open("uwgrade/look.pkl", "rb")); EG = json.load(open("work/exposure.json"))["gain"]

def frame(f):
    bgr = cv2.imread(f"work/frames/{f:05d}.jpg")
    m = cv2.imread(f"masks/clip__fish/final/{f:05d}.png", 0) > 127
    alpha = refine_alpha(m, bgr)
    fade = 1.0 if f <= FADE0 else max(0.0, 1 - (f - FADE0) / (FADE1 - FADE0))
    alpha *= fade
    rgb = np.clip(bgr[..., ::-1].astype(np.float32) / 255 * EG[f], 0, 1)
    out = look.apply(rgb, alpha if alpha.max() > 0.01 else None)
    # 8-bit with light TPDF-style dither to avoid banding in the dark teal gradients
    rng = np.random.default_rng(f)
    o = out * 255 + (rng.random(out.shape, dtype=np.float32) - rng.random(out.shape, dtype=np.float32)) * 0.7
    return np.clip(o + 0.5, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    dst = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 0; last = int(sys.argv[3]) if len(sys.argv) > 3 else N
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30000/1001", "-i", "-",
           "-i", "inputs/clip.mov", "-map", "0:v", "-map", "1:a?", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "copy", "-movflags", "+faststart", dst]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE); t0 = time.time()
    with Pool(4) as p:
        for i, b in enumerate(p.imap(frame, range(first, last), chunksize=2)):
            ff.stdin.write(b)
            if i % 20 == 0: print(f"frame {first+i}/{last} {time.time()-t0:.0f}s", flush=True)
    ff.stdin.close(); ff.wait(); print("DONE", dst, time.time() - t0, flush=True)
