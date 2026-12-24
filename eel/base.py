"""Moray clip: paths, decoding (BT.709 limited range -> float RGB) and picture IO."""
import os, sys
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[1]; WORK = REPO / "work"; sys.path.insert(0, str(REPO))
from pipeline.common import load16, save16, luma, guided_filter      # noqa
from eel import moray as M                                           # noqa
W, H, FPS, NSRC = 1520, 2704, 30000 / 1001, 1024
OW, OH = 1080, 1920
ANCHOR = dict(A=0, B=648, C=907)
TRY = "try_" if os.environ.get("EEL_TRY") else ""        # EEL_TRY=1: the 12 test pictures live in their own folders
RAW, DEN, SAMD, OUT = WORK / "raw.yuv", WORK / "den", WORK / "sam", WORK / "out"; MASKS, EYE, GRD = (WORK / (TRY + d) for d in ("mask", "eye", "graded"))
FB = W * H * 3 // 2; cv2.setNumThreads(1)                              # one OpenCV thread per process: its pool does not survive a fork


def ramp(): return M.build(FPS)
def used():
    fr = ramp()[1]; return sorted({f[1] for f in fr} | {f[2] for f in fr if f[0] == "rife"})


def yuv_rgb(buf):
    """yuv420p, limited range, left-sited chroma -> float32 RGB, full resolution"""
    a = np.frombuffer(buf, np.uint8); Y = a[:W * H].reshape(H, W).astype(np.float32); U = a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2); V = a[W * H * 5 // 4:].reshape(H // 2, W // 2)
    T = np.array([[.5, 0, 0], [0, .5, -.25]], np.float64); c = [cv2.warpAffine(p.astype(np.float32), T, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for p in (U, V)]
    y = (Y - 16) / 219; u = (c[0] - 128) / 224; v = (c[1] - 128) / 224
    return np.clip(np.stack([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u], -1), 0, 1).astype(np.float32)


_mm = None
def raw(n):
    global _mm
    if _mm is None: _mm = np.memmap(RAW, np.uint8, "r").reshape(-1, FB)
    return yuv_rgb(np.array(_mm[n]))
def den(n): return load16(DEN / f"{n:04d}.png")
def photo(p):                                            # pixel values as they are: no EXIF rotation, no colour profile
    im = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION); return im[:, :, ::-1].astype(np.float32) / 255
def small(x, w=380, h=676): return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
