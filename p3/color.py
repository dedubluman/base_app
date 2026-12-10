"""float colour helpers (sRGB D65 <-> Lab), numpy only."""
import numpy as np
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], np.float32)
_Mi = np.linalg.inv(_M).astype(np.float32); _WP = np.array([0.95047, 1.0, 1.08883], np.float32)
def srgb2lin(x): x = np.asarray(x, np.float32); return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4).astype(np.float32)
def lin2srgb(x): x = np.maximum(np.asarray(x, np.float32), 0); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)
def rgb2lab(rgb):
    """rgb in 0..1 (...,3) -> Lab (L 0..100)"""
    xyz = srgb2lin(rgb) @ _M.T / _WP; f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116).astype(np.float32)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def lab2rgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    f = np.stack([fx, fy, fz], -1); xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) * 27 / 24389).astype(np.float32) * _WP
    return lin2srgb(xyz @ _Mi.T)
def dE(a, b): return np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(-1))
