"""Half-resolution luma of every source frame, area-averaged from the Y plane -> work/y2.npy (N, 1680, 1920) uint16 = 256 * code value.   python -m pipeline.ysmall"""
import subprocess, time
import numpy as np, cv2
from .common import REPO, WORK
W, H, N = 3840, 3360, 424
if __name__ == "__main__":
    FB = W * H * 3 // 2; t0 = time.time(); B = np.lib.format.open_memmap(WORK / "y2.tmp.npy", "w+", np.uint16, (N, H // 2, W // 2))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(REPO / "input/source.mov"), "-an", "-vsync", "0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=FB)
    for i in range(N):
        a = np.frombuffer(p.stdout.read(FB), np.uint8)[:W * H].reshape(H, W).astype(np.uint16); B[i] = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * 64
    B.flush(); (WORK / "y2.tmp.npy").rename(WORK / "y2.npy"); print("done", f"{time.time() - t0:.0f}s")
