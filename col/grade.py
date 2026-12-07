"""Cinematic underwater-archaeology grade, matched to the supplied reference photograph.
Pure deterministic per-pixel maths (no generative content). Fixed global parameters -> no exposure
pumping. SAM 3.1 masks (column / terracotta objects) drive the selective grades only.
Input/outputs: float32 RGB 0..1, gamma encoded."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
P = dict(
    # background colour/brightness: gains (R,G,B) from far water (frame top) to sunlit seabed (bottom).
    # Fitted so source means (27,134,162)/(42,182,200) land on the reference's turquoise (10,140,145)/(3,117,122).
    gain_top=(0.40, 1.04, 0.90), gain_bot=(0.10, 0.66, 0.62), grad_pow=1.0,
    # contrast S-curve on the graded luminance (pivot ~0.38)
    curve=[(0.0, 0.0), (0.10, 0.065), (0.22, 0.17), (0.36, 0.34), (0.48, 0.50), (0.62, 0.66), (0.80, 0.84), (1.0, 1.0)],
    sat=1.0,
    clarity=0.50, clarity_sigma=18,
    col_amount=0.78, col_local=0.60, terr_amount=0.70, terr_local=0.45,
    sep=0.05,
)
_X = np.linspace(0, 1, 4097)
def _lut(pts): xs, ys = zip(*pts); return PchipInterpolator(xs, ys)(_X).astype(np.float32)
CURVE = _lut(P["curve"])
def apply_curve(y): return np.interp(y, _X, CURVE).astype(np.float32)
def smooth(t): return t * t * (3 - 2 * t)

def gmap(y, table):
    xs = [t[0] for t in table]; out = np.empty(y.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(y, xs, [t[1][c] / 255.0 for t in table])
    return out

# column: source luma -> aged stone / patina (base+shaft dark teal-green & olive, ochre encrustation, cream capital)
COLUMN = [(0.30, (6, 38, 32)), (0.40, (14, 62, 46)), (0.47, (30, 84, 56)), (0.53, (66, 98, 62)),
          (0.59, (122, 116, 70)), (0.66, (186, 168, 104)), (0.74, (232, 216, 156)), (0.86, (252, 240, 192))]
# terracotta fragments / amphorae: weathered bronze-brown
TERRA = [(0.28, (30, 26, 14)), (0.38, (56, 44, 22)), (0.46, (92, 76, 44)), (0.54, (122, 104, 68)), (0.64, (150, 130, 90))]

def grade(rgb, alphas=None, p=P):
    h, w, _ = rgb.shape
    t = smooth(np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    g = np.array(p["gain_top"], np.float32) * (1 - t) + np.array(p["gain_bot"], np.float32) * t
    bg = rgb * g
    yb = bg @ LUMA
    y2 = apply_curve(yb)
    bg = bg * (y2 / np.maximum(yb, 1e-4))[..., None]
    bg = y2[..., None] + (bg - y2[..., None]) * p["sat"]
    # restrained local contrast (large radius: no halos, no noise gain)
    yblur = cv2.GaussianBlur(y2, (0, 0), p["clarity_sigma"] * h / 1920.0 + 1e-3)
    bg = bg * (1 + p["clarity"] * np.clip((y2 - yblur) / np.maximum(yblur, 0.05), -0.6, 0.6))[..., None]
    out = bg
    if alphas:
        ys = rgb @ LUMA                                    # source luma drives the gradient maps
        def sel(a, table, amount, local):
            blur = cv2.GaussianBlur(ys, (0, 0), 5 * h / 1920.0 + 1e-3)
            yl = np.clip(ys + local * (ys - blur), 0, 1)    # fluting / grain detail preserved and boosted
            return (1 - amount) * out + amount * gmap(yl, table)
        ac = alphas.get("column"); at = alphas.get("terra")
        if ac is not None:
            out = out * (1 - ac[..., None]) + sel(ac, COLUMN, p["col_amount"], p["col_local"]) * ac[..., None]
        if at is not None:
            out = out * (1 - at[..., None]) + sel(at, TERRA, p["terr_amount"], p["terr_local"]) * at[..., None]
    return np.clip(out, 0, 1)
