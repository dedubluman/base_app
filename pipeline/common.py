"""Shared helpers: paths, 16-bit PNG IO, guided filter, colour metrics."""
from pathlib import Path
import json
import numpy as np, cv2

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "work"
SRC16 = WORK / "src16"
DEN16 = WORK / "den16"
N_FRAMES = 136
FULL_W, FULL_H = 3840, 3360
ANCHORS = {int(k): v for k, v in json.loads((WORK / "anchors.json").read_text()).items()} if (WORK / "anchors.json").exists() else {}
# ANCHORS: ref index (1, 2, 3 = A, B, C) -> frame index


def load16(path) -> np.ndarray:
    """16-bit PNG -> float32 RGB in [0,1]."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return np.ascontiguousarray(im[:, :, ::-1]).astype(np.float32) * (1.0 / 65535.0)


def save16(path, rgb: np.ndarray, level: int = 1):
    a = np.clip(rgb * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), np.ascontiguousarray(a[:, :, ::-1]), [cv2.IMWRITE_PNG_COMPRESSION, level])


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Gray-guide guided filter. I: HxW float32; p: HxW or HxWxC float32."""
    if p.ndim == 2:
        p = p[:, :, None]; squeeze = True
    else:
        squeeze = False
    mI = box(I, r); vI = box(I * I, r) - mI * mI
    out = np.empty_like(p)
    for c in range(p.shape[2]):
        pc = np.ascontiguousarray(p[:, :, c])
        mp = box(pc, r)
        cov = box(I * pc, r) - mI * mp
        a = cov / (vI + eps)
        b = mp - a * mI
        out[:, :, c] = box(a, r) * I + box(b, r)
    return out[:, :, 0] if squeeze else out


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def deltaE2000(rgb_a, rgb_b):
    """CIEDE2000 between two float RGB [0,1] (sRGB) images -> HxW array."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    return deltaE_ciede2000(rgb2lab(np.clip(rgb_a, 0, 1)), rgb2lab(np.clip(rgb_b, 0, 1)))


def speck_mask(rgb, thr=0.035, rad=3):
    """Small bright specks (floating particles / backscatter): white top-hat on luma."""
    y = luma(rgb).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    th = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, k)
    return th > thr
