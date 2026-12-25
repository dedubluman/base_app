"""Luma-only sharpening at output size (diver, sand, reef; none on open water or across his edge) -> fine luma grain + dither -> x264.
Frames are finished in parallel chunks, then encoded in one pass.   python -m pipeline.finish916"""
import subprocess, sys, json
import numpy as np, cv2
from multiprocessing import Pool
from .common import *
W, H = 1080, 1920; DST = REPO / "output" / "GX012676_graded_9x16.mp4"; SRC = WORK / "out"; AMOUNT, SIG, THR, THR_BG, GRAIN = .55, .9, .003, .0004, .8


def sharpen(rgb, m):
    """m: 0..1 his body / near seabed weight in steps: > .85 him (threshold against noise), below that the seabed, which is denoised over 13 frames and needs almost no threshold"""
    y = luma(rgb).astype(np.float32); d = y - cv2.GaussianBlur(y, (0, 0), SIG); him = np.clip((m - .8) / .1, 0, 1); t = THR * him + THR_BG * (1 - him); d = np.sign(d) * np.maximum(np.abs(d) - t, 0); k = np.ones((3, 3), np.uint8); s = y + AMOUNT * d * m; s = np.minimum(np.maximum(s, cv2.erode(y, k) - .012), cv2.dilate(y, k) + .012); return np.clip(rgb + (s - y)[..., None], 0, 1)


def one(j):
    rng = np.random.default_rng(7000 + j); x = load16(SRC / f"{j:04d}.png"); m = cv2.resize(cv2.imread(str(SRC / f"{j:04d}_sharp.png"), 0).astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_LINEAR); x = sharpen(x, m); Y = luma(x).astype(np.float32)
    g = rng.standard_normal(Y.shape, dtype=np.float32); g = .65 * g + .7 * cv2.GaussianBlur(g, (0, 0), .7); tp = lambda s: rng.random(s, dtype=np.float32) - rng.random(s, dtype=np.float32)
    y = 16 + 219 * Y + GRAIN * g + .5 * tp(Y.shape); cb = 128 + 224 * .5 * (x[..., 2] - Y) / (1 - .0722); cr = 128 + 224 * .5 * (x[..., 0] - Y) / (1 - .2126); o = [np.clip(np.rint(y), 16, 235).astype(np.uint8)]
    for c in (cb, cr): c = cv2.warpAffine(cv2.blur(c.astype(np.float32), (2, 2), anchor=(0, 0)), np.array([[2, 0, 0], [0, 2, 0]], float), (W // 2, H // 2), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP); o.append(np.clip(np.rint(c + tp(c.shape)), 16, 240).astype(np.uint8))
    return b"".join(a.tobytes() for a in o)


if __name__ == "__main__":
    cv2.setNumThreads(1); n = len(json.loads((WORK / "timemap.json").read_text())["out"]); DST.parent.mkdir(exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-color_range", "tv", "-colorspace", "bt709", "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "slow", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-r", "30", "-movflags", "+faststart", str(DST)], stdin=subprocess.PIPE)
    with Pool(3) as P:
        for j, b in enumerate(P.imap(one, range(n), chunksize=2)): p.stdin.write(b)
    p.stdin.close(); print("encode rc", p.wait(), DST, round(DST.stat().st_size / 1e6, 1), "MB")
