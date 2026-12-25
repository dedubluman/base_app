"""Tracking images: half-res luma averaged over +-6 registered frames, high-passed, x20 -> work/d2.npy (N, 1680, 1920) uint8.   python -m pipeline.regdn k n"""
import sys
import numpy as np, cv2
from .common import WORK
from .reg import N, HH, HW, hpass, Reg, dense
if __name__ == "__main__":
    cv2.setNumThreads(1); k, n = int(sys.argv[1]), int(sys.argv[2]); R = Reg(); lo, hi = [int(v) for v in np.linspace(0, N, n + 1)[[k, k + 1]]]; D = np.load(WORK / "d2.npy", mmap_mode="r+"); C = {}
    for i in range(lo, hi):
        nb = range(max(i - 6, 0), min(i + 7, N)); [C.pop(j) for j in [j for j in C if j < i - 6]]; R.clear()
        for j in nb:
            if j not in C: C[j] = hpass(j)
        c = C[i]; a = c.copy(); w = np.ones_like(c)
        for j in nb:
            if j == i: continue
            m = dense(R.grid(i, j), 0, 0, HW, HH); q = cv2.remap(C[j], m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=99); ok = q < 50; q = np.where(ok, q, 0); g = np.exp(-(cv2.GaussianBlur(q - c, (0, 0), 1.5) / .7) ** 2) * ok; a += g * q; w += g
        D[i] = np.clip(a / w * 20 + 128, 0, 255).astype(np.uint8)
    D.flush(); print("dn", k)
