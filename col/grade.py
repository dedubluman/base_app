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
    sat=1.0, chroma_sigma=3.0, deblock=0.9, deblock_r=5, deblock_eps=3e-4,
    clarity=0.50, clarity_sigma=18, mid_sigma=70, mid_amount=1.2, exposure=1.0,
    col_amount=0.93, col_local=0.90, terr_amount=0.85, terr_local=1.0, terr_k=2.2, terr_var=9.0, base_k=2.2,
    sep=0.05, window=0.24,
)
_X = np.linspace(0, 1, 4097)
def _lut(pts): xs, ys = zip(*pts); return PchipInterpolator(xs, ys)(_X).astype(np.float32)
CURVE = _lut(P["curve"])
def apply_curve(y): return np.interp(y, _X, CURVE).astype(np.float32)
def _guided(I, pp, r, eps):
    k = (2 * r + 1, 2 * r + 1); mI = cv2.boxFilter(I, -1, k); mp = cv2.boxFilter(pp, -1, k)
    a = (cv2.boxFilter(I * pp, -1, k) - mI * mp) / (cv2.boxFilter(I * I, -1, k) - mI * mI + eps); b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)

def smooth(t): return t * t * (3 - 2 * t)

def gmap(y, table):
    xs = [t[0] for t in table]; out = np.empty(y.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(y, xs, [t[1][c] / 255.0 for t in table])
    return out

# column parts (source luma -> graded colour). Capital: antique gold / pale sandstone. Shaft: dark olive-bronze,
# golden only on raised flutes. Base: muted olive-brown weathered stone.
CAP   = [(0.45, (96, 78, 44)), (0.56, (166, 136, 84)), (0.64, (206, 180, 120)), (0.71, (230, 210, 156)), (0.80, (246, 232, 186)), (0.92, (253, 245, 210))]
SHAFT = [(0.30, (13, 20, 14)), (0.40, (34, 46, 28)), (0.47, (66, 76, 42)), (0.52, (98, 94, 54)), (0.57, (138, 116, 66)), (0.64, (184, 154, 92))]
BASE  = [(0.38, (8, 14, 10)), (0.48, (26, 40, 28)), (0.54, (46, 60, 40)), (0.60, (72, 82, 54)), (0.68, (100, 104, 72))]
# terracotta fragments / amphorae: weathered rusty bronze-brown
TERRA = [(0.24, (30, 22, 14)), (0.32, (62, 42, 28)), (0.40, (100, 68, 44)), (0.48, (134, 96, 64)), (0.56, (160, 122, 88))]   # muted terracotta
OLIVE = [(0.24, (28, 28, 16)), (0.32, (54, 54, 30)), (0.40, (84, 80, 46)), (0.48, (112, 106, 66)), (0.56, (140, 132, 92))]   # oxidised olive / aged ceramic

def column_weights(ys, ac):
    """capital / shaft / base weights from source luma + geometry of the column mask."""
    h = ys.shape[0]; yy, _ = np.nonzero(ac > .5)
    if len(yy) < 50: return None
    y0, y1 = yy.min(), yy.max(); yr = ((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0))[:, None]
    wc = smooth(np.clip((cv2.GaussianBlur(ys, (0, 0), 3) - 0.58) / 0.07, 0, 1)) * (yr < 0.40)
    wb = smooth(np.clip((yr - 0.70) / 0.10, 0, 1)) * (1 - wc)
    return wc, np.clip(1 - wc - wb, 0, 1), wb

def compute_stats(rgb, alphas):
    """per-frame object statistics used to centre the selective grades (smoothed over time by the caller)."""
    ys = rgb @ LUMA; st = {"mo": [], "mb": None}
    for a_t in alphas.get("terra") or []:
        st["mo"].append(float((ys * a_t).sum() / a_t.sum()) if a_t.sum() >= 50 else None)
    ac = alphas.get("column")
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None and (ac * w3[2]).sum() > 1: st["mb"] = float((ys * ac * w3[2]).sum() / (ac * w3[2]).sum())
    return st

def grade(rgb, alphas=None, p=P, stats=None):
    h, w, _ = rgb.shape
    ys0 = rgb @ LUMA
    rgb = ys0[..., None] + cv2.GaussianBlur(rgb - ys0[..., None], (0, 0), p["chroma_sigma"] * h / 1920.0 + 1e-3)
    rgb_src = rgb
    # background only: edge-preserving luma smoothing at compression-block amplitude (objects / column keep full texture)
    ac0 = (alphas or {}).get("column"); at0 = (alphas or {}).get("terra") or []
    objm = np.zeros((h, w), np.float32)
    for m_ in ([ac0] if ac0 is not None else []) + list(at0): objm = np.maximum(objm, m_)
    objm = cv2.dilate(objm, np.ones((9, 9), np.uint8))
    yf = _guided(ys0, ys0, max(2, int(round(p["deblock_r"] * h / 1920.0))), p["deblock_eps"])
    dl = ((yf - ys0) * (1 - objm) * p["deblock"])[..., None]
    rgb = rgb + dl
    t = smooth(np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    g = np.array(p["gain_top"], np.float32) * (1 - t) + np.array(p["gain_bot"], np.float32) * t
    bg = rgb * g
    yb = bg @ LUMA
    y2 = apply_curve(yb)
    bg = bg * (y2 / np.maximum(yb, 1e-4))[..., None]
    bg = y2[..., None] + (bg - y2[..., None]) * p["sat"]
    yblur = cv2.GaussianBlur(y2, (0, 0), p["clarity_sigma"] * h / 1920.0 + 1e-3)
    bg = bg * (1 + p["clarity"] * np.clip((y2 - yblur) / np.maximum(yblur, 0.05), -0.6, 0.6))[..., None]
    ym = cv2.GaussianBlur(y2, (0, 0), p["mid_sigma"] * h / 1920.0 + 1e-3)
    bg = bg * (1 + p["mid_amount"] * np.clip((y2 - ym) / np.maximum(ym, 0.05), -0.5, 0.5))[..., None]
    out = bg * p["exposure"]
    ylum = out @ LUMA                                                   # split-tone: deeper petrol teal in darks, luminous turquoise in lights
    sh = (1 - smooth(np.clip(ylum / 0.38, 0, 1)))[..., None]; hi = smooth(np.clip((ylum - 0.25) / 0.35, 0, 1))[..., None]
    out = out * (1 + sh * (np.array([0.92, 0.97, 1.04], np.float32) - 1)) * (1 + hi * (np.array([1.0, 1.03, 0.99], np.float32) - 1))
    ac = (alphas or {}).get("column"); at = (alphas or {}).get("terra") or []
    if ac is not None:
        halo = cv2.GaussianBlur(ac, (0, 0), 240 * h / 1920.0 + 1e-3); halo = halo / max(float(halo.max()), 1e-3)
        out = out * (1 + p["window"] * (halo - 0.35))[..., None]      # soft luminous window around the subject
    st = stats or compute_stats(rgb, alphas or {})
    ys = rgb @ LUMA
    sblur = cv2.GaussianBlur(ys, (0, 0), 5 * h / 1920.0 + 1e-3)
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None:
            wc, ws, wb = w3
            yl = np.clip(ys + p["col_local"] * (ys - sblur), 0, 1)
            mb = st["mb"] if st["mb"] is not None else 0.5
            ylb = np.clip(0.55 + p["base_k"] * (ys - mb) + p["col_local"] * (ys - sblur), 0.36, 0.68)
            cm = gmap(yl, CAP) * wc[..., None] + gmap(yl, SHAFT) * ws[..., None] + gmap(ylb, BASE) * wb[..., None]
            col = (1 - p["col_amount"]) * out + p["col_amount"] * cm
            out = out * (1 - ac[..., None]) + col * ac[..., None]
    fine = ys - cv2.GaussianBlur(ys, (0, 0), 3 * h / 1920.0 + 1e-3)
    for a_t, mo in zip(at, st["mo"]):
        if a_t.sum() < 50 or mo is None: continue
        core = cv2.GaussianBlur(cv2.erode(a_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 1.0)   # pull the edge in: SAM boundary sits a few px outside
        band = np.clip(cv2.dilate(a_t, np.ones((15, 15), np.uint8)) - cv2.erode(a_t, np.ones((15, 15), np.uint8)), 0, 1)
        brighter = smooth(np.clip((ys - (mo + 0.04)) / 0.05, 0, 1))                       # seabed pixels brighter than the object, near its edge
        a_t = core * (1 - band * brighter)
        if float(a_t.sum()) > 60000:                                                      # large cluster: sand gaps between ceramics are brighter than the ceramics themselves
            a_t = a_t * (1 - smooth(np.clip((ys - (mo + 0.07)) / 0.05, 0, 1)))
        yl = np.clip(0.355 + p["terr_k"] * (ys - mo) + p["terr_local"] * fine, 0.24, 0.58)
        rel = np.clip((cv2.GaussianBlur(ys, (0, 0), 14 * h / 1920.0 + 1e-3) - mo) * p["terr_var"], -1, 1)   # brighter parts of the object -> warmer terracotta, darker -> olive-brown
        mixv = np.clip(0.30 - 0.35 * rel, 0, 0.65)[..., None]
        tc = gmap(yl, TERRA) * (1 - mixv) + gmap(yl, OLIVE) * mixv
        col = (1 - p["terr_amount"]) * out + p["terr_amount"] * tc
        out = out * (1 - a_t[..., None]) + col * a_t[..., None]
    return np.clip(out, 0, 1)
