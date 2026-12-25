"""Full-frame proxies of every source frame, straight from the YUV planes in float (no 8-bit step):
work/proxy.npy (N, 840, 960, 3) RGB uint8 for tracking / matching;  work/pf.npy (N, 928, 1060, 3) RGB float16-scaled uint16 for the look.
   python -m pipeline.proxies"""
import subprocess, sys, time
import numpy as np, cv2
from .common import REPO, WORK
W, H, N = 3840, 3360, 424
M709 = (1.5748, .1873, .4681, 1.8556)


def rgb(y, u, v):
    y, u, v = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
    return np.stack([y + M709[0] * v, y - M709[1] * u - M709[2] * v, y + M709[3] * u], -1).astype(np.float32)


def small(a, w, h):
    """area resize of the three planes; 4:2:0 chroma is left-sited (half a chroma pixel = .25 chroma px to the left): shifted before resizing"""
    Y = a[:W * H].reshape(H, W).astype(np.float32); U = a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).astype(np.float32); V = a[W * H * 5 // 4:].reshape(H // 2, W // 2).astype(np.float32)
    M = np.array([[1, 0, .25], [0, 1, 0]], np.float64); c = [cv2.warpAffine(p, M, (W // 2, H // 2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for p in (U, V)]
    return rgb(*[cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA) for p in (Y, c[0], c[1])])


if __name__ == "__main__":
    cv2.setNumThreads(2); FB = W * H * 3 // 2; t0 = time.time()
    A = np.lib.format.open_memmap(WORK / "proxy.tmp.npy", "w+", np.uint8, (N, 840, 960, 3)); B = np.lib.format.open_memmap(WORK / "pf.tmp.npy", "w+", np.uint16, (N, 928, 1060, 3))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(REPO / "input/source.mov"), "-an", "-vsync", "0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=FB)
    i = 0
    while True:
        b = p.stdout.read(FB)
        if len(b) < FB: break
        a = np.frombuffer(b, np.uint8); s = small(a, 1060, 928); B[i] = np.clip(s * 65535 + .5, 0, 65535).astype(np.uint16)
        A[i] = np.clip(cv2.resize(s, (960, 840), interpolation=cv2.INTER_AREA) * 255 + .5, 0, 255).astype(np.uint8); i += 1
        if i % 50 == 0: print(i, f"{time.time() - t0:.0f}s", flush=True)
    A.flush(); B.flush(); (WORK / "proxy.tmp.npy").rename(WORK / "proxy.npy"); (WORK / "pf.tmp.npy").rename(WORK / "pf.npy"); print("frames", i, f"{time.time() - t0:.0f}s", flush=True)
