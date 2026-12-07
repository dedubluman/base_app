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
    gain_top=(0.40, 1.04, 0.90), gain_bot=(0.10, 0.56, 0.53), grad_pow=1.0,
    # contrast S-curve on the graded luminance (pivot ~0.38)
    curve=[(0.0, 0.0), (0.10, 0.065), (0.22, 0.17), (0.36, 0.34), (0.48, 0.50), (0.62, 0.66), (0.80, 0.84), (1.0, 1.0)],
    sat=1.0,
    clarity=0.50, clarity_sigma=18, mid_sigma=70, mid_amount=1.1, exposure=0.94,
    col_amount=0.93, col_local=0.90, terr_amount=0.90, terr_local=1.2, terr_k=2.4, base_k=2.2,
    sep=0.05, window=0.24,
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

# column parts (source luma -> graded colour). Capital: antique gold / pale sandstone. Shaft: dark olive-bronze,
# golden only on raised flutes. Base: muted olive-brown weathered stone.
CAP   = [(0.45, (96, 74, 36)), (0.56, (168, 132, 72)), (0.64, (212, 176, 106)), (0.71, (236, 206, 144)), (0.80, (248, 228, 176)), (0.92, (253, 242, 204))]
SHAFT = [(0.30, (10, 16, 10)), (0.40, (26, 36, 20)), (0.47, (52, 62, 30)), (0.52, (86, 86, 40)), (0.57, (140, 118, 56)), (0.64, (186, 156, 78))]
BASE  = [(0.38, (8, 14, 10)), (0.48, (26, 40, 28)), (0.54, (46, 60, 40)), (0.60, (72, 82, 54)), (0.68, (100, 104, 72))]
# terracotta fragments / amphorae: weathered rusty bronze-brown
TERRA = [(0.24, (36, 24, 14)), (0.34, (74, 46, 26)), (0.42, (120, 78, 44)), (0.50, (152, 104, 62)), (0.58, (172, 126, 82))]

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
    # mid-scale tonal separation of seabed / water lighting (large radius -> no halos, no noise gain)
    ym = cv2.GaussianBlur(y2, (0, 0), p["mid_sigma"] * h / 1920.0 + 1e-3)
    bg = bg * (1 + p["mid_amount"] * np.clip((y2 - ym) / np.maximum(ym, 0.05), -0.5, 0.5))[..., None]
    out = bg * p["exposure"]
    if alphas and alphas.get("column") is not None:
        halo = cv2.GaussianBlur(alphas["column"], (0, 0), 240 * h / 1920.0 + 1e-3)
        halo = halo / max(float(halo.max()), 1e-3)
        lift = 1 + p["window"] * (halo - 0.35)                       # +~6% near the column, -~2% far away
        out = out * lift[..., None]
    if alphas:
        ys = rgb @ LUMA                                    # source luma drives the gradient maps
        def sel(a, table, amount, local):
            blur = cv2.GaussianBlur(ys, (0, 0), 5 * h / 1920.0 + 1e-3)
            yl = np.clip(ys + local * (ys - blur), 0, 1)    # fluting / grain detail preserved and boosted
            return (1 - amount) * out + amount * gmap(yl, table)
        ac = alphas.get("column"); at = alphas.get("terra")
        if ac is not None:
            blur = cv2.GaussianBlur(ys, (0, 0), 5 * h / 1920.0 + 1e-3)
            yl = np.clip(ys + p["col_local"] * (ys - blur), 0, 1)
            yy, xx = np.nonzero(ac > .5)
            if len(yy) > 50:
                y0, y1 = yy.min(), yy.max(); yr = ((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0))[:, None]
                wc = smooth(np.clip((cv2.GaussianBlur(ys, (0, 0), 3) - 0.58) / 0.07, 0, 1)) * (yr < 0.40)
                wb = smooth(np.clip((yr - 0.70) / 0.10, 0, 1)) * (1 - wc)
                ws = np.clip(1 - wc - wb, 0, 1)
                mb = float((ys * ac * wb).sum() / max((ac * wb).sum(), 1.0))
                ylb = np.clip(0.55 + p["base_k"] * (ys - mb) + p["col_local"] * (ys - blur), 0.36, 0.68)
                cm = gmap(yl, CAP) * wc[..., None] + gmap(yl, SHAFT) * ws[..., None] + gmap(ylb, BASE) * wb[..., None]
                col = (1 - p["col_amount"]) * out + p["col_amount"] * cm
                out = out * (1 - ac[..., None]) + col * ac[..., None]
        for a_t in (at or []):
            if a_t.sum() < 50: continue
            blur = cv2.GaussianBlur(ys, (0, 0), 5 * h / 1920.0 + 1e-3)
            mo = float((ys * a_t).sum() / a_t.sum())                    # THIS object's mean luma (stable over time)
            fine = ys - cv2.GaussianBlur(ys, (0, 0), 3 * h / 1920.0 + 1e-3)
            yl = np.clip(0.40 + p["terr_k"] * (ys - mo) + p["terr_local"] * fine, 0.24, 0.58)
            col = (1 - p["terr_amount"]) * out + p["terr_amount"] * gmap(yl, TERRA)
            out = out * (1 - a_t[..., None]) + col * a_t[..., None]
    return np.clip(out, 0, 1)
