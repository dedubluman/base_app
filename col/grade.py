"""Cinematic underwater-archaeology grade. Pure deterministic per-pixel maths (no generative
content): fixed global parameters -> no exposure pumping; SAM column mask only for the
selective column grade. Input/outputs: float32 RGB 0..1 (gamma encoded, BT.709)."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
P = dict(
    # source luma -> graded luma (PCHIP). deep water darker than seabed, no clipping at either end
    curve=[(0.0, 0.0), (0.33, 0.02), (0.38, 0.055), (0.42, 0.105), (0.48, 0.175), (0.56, 0.265),
           (0.64, 0.385), (0.72, 0.53), (0.80, 0.655), (0.90, 0.83), (1.0, 1.0)],
    # colour balance gains (R,G,B) at top-of-frame (deep water) and bottom (sunlit seabed)
    gain_top=(0.38, 0.92, 1.08), gain_bot=(0.98, 1.06, 0.74),
    sat=0.88,                    # global chroma scale after balance
    col_amount=0.62,             # strength of bronze gradient-map on the column
    col_local=0.55,              # local-contrast boost inside column
    clarity=0.45, clarity_sigma=18,   # restrained global local-contrast (luma only)
    sep=0.06,                    # subtle background darkening around the column
)
_CURVE = None
def curve_lut(p=P):
    global _CURVE
    xs, ys = zip(*p["curve"]); f = PchipInterpolator(xs, ys)
    _CURVE = f(np.linspace(0, 1, 4097)).astype(np.float32); return _CURVE

def apply_curve(y):
    if _CURVE is None: curve_lut()
    return np.interp(y, np.linspace(0, 1, 4097), _CURVE).astype(np.float32)

def smooth(t): return t * t * (3 - 2 * t)

# bronze / olive gradient map for the column (luma 0..1 of the graded column -> RGB)
BRONZE = [(0.00, (0.035, 0.060, 0.045)), (0.18, (0.085, 0.115, 0.075)), (0.38, (0.300, 0.270, 0.140)),
          (0.60, (0.520, 0.430, 0.220)), (0.80, (0.760, 0.640, 0.380)), (1.00, (0.930, 0.850, 0.620))]
def bronze_map(y):
    xs = [b[0] for b in BRONZE]; out = np.empty(y.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(y, xs, [b[1][c] for b in BRONZE])
    return out

def grade(rgb, alpha=None, p=P, dist=None):
    h, w, _ = rgb.shape
    y = rgb @ LUMA
    y2 = apply_curve(y)
    ratio = y2 / np.maximum(y, 1e-4)
    out = rgb * ratio[..., None]
    # depth-dependent colour balance, luminance preserved
    t = smooth(np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    g = np.array(p["gain_top"], np.float32) * (1 - t) + np.array(p["gain_bot"], np.float32) * t
    out = out * g
    y3 = out @ LUMA
    out = out * (y2 / np.maximum(y3, 1e-4))[..., None]
    # chroma scale around luma
    out = y2[..., None] + (out - y2[..., None]) * p["sat"]
    # restrained local contrast on luma (large radius: no halos / noise gain)
    yb = cv2.GaussianBlur(y2, (0, 0), p["clarity_sigma"] * h / 1920.0 + 1e-3)
    gain = 1 + p["clarity"] * np.clip((y2 - yb) / np.maximum(yb, 0.05), -0.6, 0.6)
    out = out * gain[..., None]
    if alpha is not None:
        a = alpha[..., None]
        # background separation: slight darkening in a wide halo (never touches the column)
        if dist is not None:
            out = out * (1 - p["sep"] * dist[..., None] * (1 - a))
        # selective column grade: bronze gradient map keyed on the graded luma, original texture kept
        yc = out @ LUMA
        # local contrast inside the column (unsharp on luma, radius ~ fluting scale)
        blur = cv2.GaussianBlur(yc, (0, 0), 6)
        yl = np.clip(yc + p["col_local"] * (yc - blur), 0, 1)
        gm = bronze_map(np.clip(yl * 1.35, 0, 1))
        # keep a little of the original chroma variation so it does not look painted
        col = (1 - p["col_amount"]) * (out * (yl / np.maximum(yc, 1e-4))[..., None]) + p["col_amount"] * gm
        out = out * (1 - a) + col * a
    return np.clip(out, 0, 1)
