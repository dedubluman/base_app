"""600 output frames: real graded pictures, RIFE v4.26 for the missing timestamps, sharpness matched to the two real neighbours.
python -m dive.assemble k n threads | finish"""
import sys, json, os, time, subprocess
import numpy as np, cv2
from multiprocessing import Pool
from pipeline.common import *
import divemap
W, H = 1080, 1920; FR = divemap.build(15.)[3]; OUT = WORK / "out"; DST = REPO / "output" / "selfie_dive_graded_9x16.mp4"
band = lambda y: cv2.GaussianBlur(y, (0, 0), .7) - cv2.GaussianBlur(y, (0, 0), 2.2)
ene = lambda y: np.sqrt(cv2.GaussianBlur(band(y) ** 2, (0, 0), 10) + 1e-8)


def match(x, A, B, t):
    y, a, b = (luma(v).astype(np.float32) for v in (x, A, B)); g = np.clip(((1 - t) * ene(a) + t * ene(b)) / ene(y), 1, 1.7); g = cv2.GaussianBlur(g, (0, 0), 6); return np.clip(x + ((g - 1) * band(y))[..., None], 0, 1), float(g.mean())


def run(k, n, th):
    import torch; from pipeline.rife import RIFE
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); net = RIFE(); J = [(j, f) for j, f in enumerate(FR)]; J = [J[i] for i in np.array_split(np.arange(len(J)), n)[k]]; t0 = time.time(); d = 0; m8 = lambda i: cv2.imread(str(WORK / "crop" / f"{i:04d}_sharp.png"), 0)
    for j, f in J:
        o = OUT / f"{j:04d}.png"
        if o.exists(): continue
        if f[0] == "real": os.link(WORK / "crop" / f"{f[1]:04d}_sharp.png", OUT / f"{j:04d}_sharp.png") if not (OUT / f"{j:04d}_sharp.png").exists() else 0; os.link(WORK / "crop" / f"{f[1]:04d}.png", o); continue
        A, B = (load16(WORK / "crop" / f"{i:04d}.png") for i in f[1:3]); t = f[3]; x, g = match(net.interp(A, B, t), A, B, t); cv2.imwrite(str(OUT / f"{j:04d}_sharp.png"), ((1 - t) * m8(f[1]) + t * m8(f[2])).astype(np.uint8)); save16(OUT / f"tmp{k}.png", x); os.replace(OUT / f"tmp{k}.png", o); d += 1
        if d in (1, 3) or d % 20 == 0: print(k, j, f, "gain", round(g, 2), round((time.time() - t0) / d, 1), "s each", flush=True)
    print(k, "done", flush=True)


AMOUNT, SIG, THR, GRAIN = .6, .9, .003, .8
def sharpen(rgb, m):
    y = luma(rgb).astype(np.float32); d = y - cv2.GaussianBlur(y, (0, 0), SIG); d = np.sign(d) * np.maximum(np.abs(d) - THR, 0); k = np.ones((3, 3), np.uint8); s = y + AMOUNT * d * m; s = np.minimum(np.maximum(s, cv2.erode(y, k) - .012), cv2.dilate(y, k) + .012); return np.clip(rgb + (s - y)[..., None], 0, 1)
def yuv(j):
    rng = np.random.default_rng(7000 + j); x = sharpen(load16(OUT / f"{j:04d}.png"), cv2.imread(str(OUT / f"{j:04d}_sharp.png"), 0).astype(np.float32) / 255); Y = luma(x).astype(np.float32)
    g = rng.standard_normal(Y.shape, dtype=np.float32); g = .65 * g + .7 * cv2.GaussianBlur(g, (0, 0), .7); tp = lambda s: rng.random(s, dtype=np.float32) - rng.random(s, dtype=np.float32)
    y = 16 + 219 * Y + GRAIN * g + .5 * tp(Y.shape); cb = 128 + 112 * (x[..., 2] - Y) / .9278; cr = 128 + 112 * (x[..., 0] - Y) / .7874; o = [np.clip(np.rint(y), 16, 235).astype(np.uint8)]
    for c in (cb, cr): c = cv2.sepFilter2D(c.astype(np.float32), -1, np.array([.25, .5, .25], np.float32), np.array([.5, .5], np.float32), anchor=(1, 0))[::2, ::2]; o.append(np.clip(np.rint(c + tp(c.shape)), 16, 240).astype(np.uint8))
    return b"".join(a.tobytes() for a in o)
def finish():
    cv2.setNumThreads(1); DST.parent.mkdir(exist_ok=True); n = len(FR); assert n == 600 and all((OUT / f"{j:04d}.png").exists() for j in range(n))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-color_range", "tv", "-colorspace", "bt709", "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "slow", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-r", "30", "-movflags", "+faststart", str(DST)], stdin=subprocess.PIPE)
    with Pool(3) as P:
        for b in P.imap(yuv, range(n), chunksize=2): p.stdin.write(b)
    p.stdin.close(); print("encode rc", p.wait(), DST, round(DST.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__": finish() if sys.argv[1] == "finish" else run(*map(int, sys.argv[1:4]))
