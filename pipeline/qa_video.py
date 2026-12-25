"""Checks on the finished video (or work/out): duplicates / uneven steps in slow motion, flicker of water, sand and copper, banding, ffprobe facts.
   python -m pipeline.qa_video [--mp4]"""
import argparse, json, subprocess
import numpy as np, cv2
from .common import *
from . import plan as PL, look as LK
MP4 = REPO / "output" / "GX012724_graded_9x16.mp4"; OW, OH = 1080, 1920


def frames(mp4):
    if mp4:
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(MP4), "-vf", "scale=270:480:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        while True:
            b = p.stdout.read(270 * 480 * 3)
            if len(b) < 270 * 480 * 3: break
            yield np.frombuffer(b, np.uint8).reshape(480, 270, 3).astype(np.float32) / 255
    else:
        n = len(json.loads((WORK / "timemap.json").read_text())["out"])
        for j in range(n): yield cv2.resize(cv2.imread(str(WORK / "out" / f"{j:04d}.png"))[:, :, ::-1].astype(np.float32) / 255, (270, 480), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mp4", action="store_true"); a = ap.parse_args(); T = json.loads((WORK / "timemap.json").read_text())["out"]; t = np.array([o["u"] for o in T]) / PL.FPS; F = [f for f in frames(a.mp4)]; n = len(F); print("frames decoded", n, "expected", len(T)); lab = np.stack([LK.to_lab(f) for f in F]).astype(np.float32)
    d = np.array([np.abs(lab[k + 1] - lab[k]).mean() for k in range(n - 1)]); S = [(0, 4.2), (4.6, 6.2), (6.8, 9), (9.6, 13.9), (14.4, 16), (16.7, 25), (25.9, 27.2), (27.7, 29.9), (30.2, 31.2)]
    for x, y in S: q = d[(t[1:] >= x) & (t[1:] <= y)]; print(f"  t {x}-{y}: mean |frame difference| {q.mean():.2f}, smallest {q.min():.2f} ({q.min() / np.median(q):.2f} of the median), largest {q.max() / np.median(q):.2f}x, even/odd ratio {q[::2].mean() / q[1::2].mean():.2f}")
    # flicker: regional mean Lab, deviation from a local quadratic trend (9 frames)
    R = {"top": (slice(0, 70), slice(0, 270)), "upper water": (slice(110, 200), slice(20, 250)), "lower left": (slice(380, 470), slice(0, 80)), "lower right": (slice(380, 470), slice(190, 270)), "whole": (slice(0, 480), slice(0, 270))}
    for nm, (r, c) in R.items():
        m = lab[:, r, c].mean((1, 2)); e = np.zeros_like(m)
        for k in range(n): i0, i1 = max(0, k - 4), min(n, k + 5); x = np.arange(i0, i1) - k; e[k] = m[k] - np.array([np.polyval(np.polyfit(x, m[i0:i1, ch], 2), 0) for ch in range(3)])
        w = np.abs(e).max(1).argsort()[::-1][:3]; print(f"  flicker {nm:12s} rms L,a,b {np.sqrt((e ** 2).mean(0)).round(2)} max {np.abs(e).max(0).round(2)} at t {t[w].round(2)}")
    if a.mp4: print(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,color_range,color_space,color_primaries,color_transfer:format=duration,size,bit_rate", "-of", "default=nw=1", str(MP4)], capture_output=True, text=True).stdout)
