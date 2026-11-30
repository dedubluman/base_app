#!/usr/bin/env python3
"""Render the graded video.

    python cine_render.py --model work/grade_model --out output/NAME.mp4 [--frames 0:433] [--preview]

Frames are graded in parallel workers (global look + class secondaries + tracked
glow window), written in order to ffmpeg as 16-bit RGB with +-1 LSB dither, scaled
to 1080 px height (aspect kept), encoded H.264 High / yuv420p / BT.709 limited range.
The source AAC track is copied without re-encoding.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from cine_util import MROOT, frame  # noqa: E402

SRC = REPO / "inputs" / "dive.mov"
N = 433
FPS = "30000/1001"
_G = None
_HEAD = None


def load_alphas(t: int, h: int, w: int) -> dict:
    out = {}
    for c in ("body", "shorts", "stick", "fins"):
        m = cv2.imread(str(MROOT / "final" / c / f"{t:05d}.png"), 0)
        out[c] = np.zeros((h, w), np.float32) if m is None else m.astype(np.float32) / 255.0
    return out


def head_track(n: int = N, smooth: int = 9) -> np.ndarray:
    """(n,2) head-top position per frame from the final body alphas, temporally smoothed."""
    pts = np.full((n, 2), np.nan, np.float32)
    for t in range(n):
        m = cv2.imread(str(MROOT / "final" / "body" / f"{t:05d}.png"), 0)
        if m is None:
            continue
        ys, xs = np.nonzero(m > 127)
        if len(ys) < 2000:
            continue
        y0 = ys.min()
        top = (ys < y0 + 30)
        pts[t] = (xs[top].mean(), y0)
    # fill gaps, then median + gaussian smoothing so the glow window never jitters
    for k in range(2):
        v = pts[:, k]
        idx = np.arange(n)
        ok = ~np.isnan(v)
        v[~ok] = np.interp(idx[~ok], idx[ok], v[ok]) if ok.any() else 0
        v = np.array([np.median(v[max(0, i - 4):i + 5]) for i in range(n)])
        ker = cv2.getGaussianKernel(smooth * 2 + 1, smooth / 2).ravel()
        vp = np.pad(v, smooth, mode="edge")
        pts[:, k] = np.convolve(vp, ker, mode="valid")
    return pts


def _init(model_path, head):
    global _G, _HEAD
    import cine_grade as G
    _G = G.Grade.load(Path(model_path))
    _HEAD = head
    cv2.setNumThreads(1)


def _work(t: int):
    x = frame(t).astype(np.float32) / 255.0
    h, w = x.shape[:2]
    al = load_alphas(t, h, w)
    cx, top = _HEAD[t]
    head = (float(cx), float(top) - 0.22 * h)
    y = _G(x, al, head)
    rng = np.random.default_rng(1000 + t)
    n = (rng.random((h, w, 1), np.float32) - rng.random((h, w, 1), np.float32)) / 255.0
    return t, (np.clip(y + n, 0, 1) * 65535.0 + 0.5).astype(np.uint16)


def encoder(dst: Path, w: int, h: int, out_h: int = 1080, crf: int = 14, audio: bool = True):
    out_w = int(round(w * out_h / h / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}",
           "-r", FPS, "-i", "-"]
    if audio:
        cmd += ["-i", str(SRC)]
    cmd += ["-map", "0:v:0"]
    if audio:
        cmd += ["-map", "1:a:0", "-c:a", "copy"]
    cmd += ["-vf", f"scale={out_w}:{out_h}:flags=lanczos+accurate_rnd+full_chroma_int:"
                   "out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", str(crf),
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-color_range", "tv", "-movflags", "+faststart", str(dst)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE), out_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="work/grade_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=f"0:{N}")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crf", type=int, default=14)
    a = ap.parse_args()
    s, e = map(int, a.frames.split(":"))
    head = head_track()
    h, w = frame(0).shape[:2]
    full = (s, e) == (0, N)
    proc, out_w = encoder(Path(a.out), w, h, crf=a.crf, audio=full)
    print(f"encoding {e - s} frames -> {out_w}x1080 {a.out}", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(a.model, head)) as pool:
        for k, (t, y16) in enumerate(pool.imap(_work, range(s, e), chunksize=1)):
            proc.stdin.write(y16.tobytes())
            if k % 25 == 0:
                print("frame", t, flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print("done", a.out)


if __name__ == "__main__":
    main()
