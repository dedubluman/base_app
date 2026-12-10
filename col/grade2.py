"""Correction-pass grade (v2). Deterministic float32 per-pixel maths; SAM 3.1 masks drive selective, class-based adjustments.
ALL class colours live in CLASSES (CIELAB tables: source-luma -> L*, a*, b*) and PARAMS; edit them there only."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
smooth = lambda t: t * t * (3 - 2 * t)
# ---------------------------------------------------------------- parameter table
PARAMS = dict(
    gain_top=(1.52, 1.14, 0.87), gain_bot=(1.0, 0.64, 0.55),           # water gains, top -> bottom (R,G,B)
    curve=[(0, 0), (0.10, 0.065), (0.22, 0.17), (0.36, 0.34), (0.48, 0.50), (0.62, 0.66), (0.80, 0.84), (1, 1)],
    chroma_sigma=3.0, deblock=0.9, deblock_r=5, deblock_eps=3e-4,
    clarity=0.30, clarity_sigma=18, mid_sigma=70, mid_amount=0.9,
    water_detail=0.85,                                                     # HF governor (sigma 1.2 px) on the water
    window=0.14, vig=0.55,                                                 # footage-derived power window around the column, corner falloff
    ring_px=16,                                                             # bg luma-ratio is inpainted this far from objects (halo control)
    col_amount=0.93, col_local=0.25,
    detail=dict(capital=1.1, shaft=0.80, base=0.80, frag=0.85, amph=0.95, far=0.9),
    # per-class: (centre luma, slope k) mapping object-relative source luma to table position
    frag_centre=0.47, frag_k=3.0, amph_centre=0.33, amph_k=2.2, base_centre=0.55, base_k=2.2,
    foot_warm=(8.0, 7.0), foot_px=70,                                      # bronze ring (da*, db*) around the column foot
    far_haze=dict(far_shaft=0.35, far_plate=0.35, block=0.20, far_frag=0.20, slab=0.20, bowl=0.15),
    far_lum=0.62,                                                           # strength of the mild luminance correction on far objects
)
# ---------------------------------------------------------------- class colour tables  (src luma, L*, a*, b*)
CLASSES = dict(
    capital=[(0.30, 58, -2, 26), (0.45, 66, -3, 29), (0.56, 76, -3, 32), (0.64, 84, -3, 33), (0.71, 90, -3, 33), (0.80, 95, -3, 30), (0.92, 98, -2, 22)],
    shaft=[(0.30, 17, -17, 8), (0.40, 25, -21, 10), (0.47, 31, -24, 12), (0.52, 37, -23, 14), (0.57, 45, -19, 18), (0.64, 56, -12, 26)],
    base=[(0.38, 20, -24, 1), (0.48, 31, -30, 2), (0.54, 38, -31, 2), (0.60, 45, -29, 5), (0.68, 54, -24, 10)],
    frag_warm=[(0.24, 14, 5, 10), (0.32, 26, 5, 15), (0.40, 38, 4, 19), (0.48, 47, 3, 22), (0.56, 56, 2, 24)],
    frag_olive=[(0.24, 14, -6, 9), (0.32, 26, -9, 13), (0.40, 38, -10, 16), (0.48, 47, -10, 18), (0.56, 56, -9, 20)],
)
def _lab2rgb(L, a, b): return cv2.cvtColor(np.float32([[[L, a, b]]]), cv2.COLOR_LAB2RGB)[0, 0]
TABLES = {k: [(y, tuple(float(c) for c in _lab2rgb(L, a, b))) for y, L, a, b in v] for k, v in CLASSES.items()}
# legacy RGB tables for the amphora class (already on target; do not change)
AMPH_T = [(0.24, (30, 22, 14)), (0.32, (62, 42, 28)), (0.40, (100, 68, 44)), (0.48, (134, 96, 64)), (0.56, (160, 122, 88))]
AMPH_O = [(0.24, (28, 28, 16)), (0.32, (54, 54, 30)), (0.40, (84, 80, 46)), (0.48, (112, 106, 66)), (0.56, (140, 132, 92))]
TABLES["amph_t"] = [(y, tuple(c / 255 for c in v)) for y, v in AMPH_T]; TABLES["amph_o"] = [(y, tuple(c / 255 for c in v)) for y, v in AMPH_O]
GROUPS = dict(frag=["sculpt_r", "sculpt_ul"], amph=["amph_l", "pile"])
FAR = dict(far_shaft="shaft", far_plate="base", block="frag", far_frag="frag", slab="frag", bowl="amph")
ALL_OBJ = GROUPS["frag"] + GROUPS["amph"] + list(FAR)
_X = np.linspace(0, 1, 4097); _CURVE = PchipInterpolator(*zip(*PARAMS["curve"]))(_X).astype(np.float32)
def apply_curve(y): return np.interp(y, _X, _CURVE).astype(np.float32)
def gmap(y, name):
    t = TABLES[name]; xs = [r[0] for r in t]; out = np.empty(y.shape + (3,), np.float32)
    for c in range(3): out[..., c] = np.interp(y, xs, [r[1][c] for r in t])
    return out
def rgb2lab(x): return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2LAB)
def lab2rgb(x): return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_LAB2RGB)
def gf(x, s): return cv2.GaussianBlur(x, (0, 0), s)
def _guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); mI, mp = cv2.blur(I, k), cv2.blur(p, k); cov = cv2.blur(I * p, k) - mI * mp
    var = cv2.blur(I * I, k) - mI * mI; a = cov / (var + eps); b = mp - a * mI; return cv2.blur(a, k) * I + cv2.blur(b, k)
def norm_fill(x, m, s):
    """inpaint x where m>0 from its surroundings (normalised convolution)."""
    k = 1 - m; num = gf(x * (k if x.ndim == 2 else k[..., None]), s); den = np.maximum(gf(k, s), 1e-3)
    return num / (den if x.ndim == 2 else den[..., None])
def hf_gov(x, k, s):  # scale the high-frequency part (sigma s) of x by k
    lp = gf(x, s); return lp + k * (x - lp)
def column_weights(ys, ac):
    h = ys.shape[0]; yy, _ = np.nonzero(ac > .5)
    if len(yy) < 50: return None
    y0, y1 = yy.min(), yy.max(); yr = ((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0))[:, None]
    wc = smooth(np.clip((gf(ys, 3) - 0.58) / 0.07, 0, 1)) * (yr < 0.40); wb = smooth(np.clip((yr - 0.70) / 0.10, 0, 1)) * (1 - wc)
    return wc, np.clip(1 - wc - wb, 0, 1), wb
def compute_stats(rgb, al):
    """per-frame mean source luma of every object (+ column base); the caller smooths these over time."""
    ys = rgb @ LUMA; st = {"mo": {}, "mb": None}
    for n in ALL_OBJ:
        a = al.get(n); st["mo"][n] = float((ys * a).sum() / a.sum()) if a is not None and a.sum() >= 30 else None
    ac = al.get("column")
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None and (ac * w3[2]).sum() > 1: st["mb"] = float((ys * ac * w3[2]).sum() / (ac * w3[2]).sum())
    return st
def _bbox(a, pad=14, thr=0.01):
    ys, xs = np.nonzero(a > thr)
    if len(ys) == 0: return None
    return slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1)

def grade(rgb, al, p=PARAMS, stats=None):
    h, w, _ = rgb.shape; s = h / 1920.0; st = stats or compute_stats(rgb, al)
    ys0 = rgb @ LUMA
    rgb = ys0[..., None] + gf(rgb - ys0[..., None], p["chroma_sigma"] * s + 1e-3)       # chroma-only smoothing (kills 8x8 colour blocks)
    allm = np.zeros((h, w), np.float32)
    for n in ["column"] + ALL_OBJ:
        if al.get(n) is not None: allm = np.maximum(allm, al[n])
    objm = cv2.dilate(allm, np.ones((9, 9), np.uint8))
    yf = _guided(ys0, ys0, max(2, int(round(p["deblock_r"] * s))), p["deblock_eps"])
    rgb_d = rgb + ((yf - ys0) * (1 - objm) * p["deblock"])[..., None]
    ys = rgb_d @ LUMA
    # ---------------- water / background
    t = smooth(np.linspace(0, 1, h, dtype=np.float32))[:, None, None]
    g = np.array(p["gain_top"], np.float32) * (1 - t) + np.array(p["gain_bot"], np.float32) * t
    bg = rgb_d * g; yb = bg @ LUMA; y2 = apply_curve(yb); bg = bg * (y2 / np.maximum(yb, 1e-4))[..., None]
    # local contrast computed on a luma with the objects inpainted from the water -> no dark rim next to bright objects
    big = cv2.dilate(allm, np.ones((15, 15), np.uint8)); yfill = y2 * (1 - big) + norm_fill(y2, big, 12 * s + 1) * big
    yblur = gf(yfill, p["clarity_sigma"] * s + 1e-3); bg = bg * (1 + p["clarity"] * np.clip((yfill - yblur) / np.maximum(yblur, .05), -.6, .6))[..., None]
    ym = gf(yfill, p["mid_sigma"] * s + 1e-3); bg = bg * (1 + p["mid_amount"] * np.clip((yfill - ym) / np.maximum(ym, .05), -.5, .5))[..., None]
    yl = bg @ LUMA                                                                         # split-tone: deeper petrol teal in darks
    sh = (1 - smooth(np.clip(yl / .38, 0, 1)))[..., None]; hi = smooth(np.clip((yl - .25) / .35, 0, 1))[..., None]
    bg = bg * (1 + sh * (np.array([.97, .98, 1.03], np.float32) - 1)) * (1 + hi * (np.array([1.0, 1.02, .99], np.float32) - 1))
    ac = al.get("column")
    if ac is not None and ac.sum() > 1000:                                                 # footage-derived power window + corner falloff
        halo = gf(ac, 240 * s + 1e-3); halo = halo / max(float(halo.max()), 1e-3)
        yy, xx = np.nonzero(ac > .5); cy, cx = yy.mean() / h, xx.mean() / w
    else: halo = np.zeros((h, w), np.float32); cy, cx = .5, .5
    Y, Xg = np.mgrid[0:h, 0:w].astype(np.float32); r = np.sqrt(((Xg / w - cx) * .56) ** 2 + (Y / h - cy) ** 2)
    f = (1 + p["window"] * (halo - .35)) * (1 - p["vig"] * smooth(np.clip((r - .30) / .55, 0, 1)))
    bg = bg * f[..., None]
    bg = hf_gov(bg, p["water_detail"], 1.2 * s + .3)
    # halo control: the luma ratio (graded/orig) near objects is inpainted from the water ratio further away
    ring = np.clip(gf(cv2.dilate(allm, np.ones((int(p["ring_px"] * 2 * s) | 1, int(p["ring_px"] * 2 * s) | 1), np.uint8)), 1.5 * s + .5), 0, 1)
    F = (bg @ LUMA) / np.maximum(ys0, 1e-3); Fc = np.clip(F, .2, 1.5); Ff = norm_fill(Fc, np.clip(ring * 1.0, 0, 1), 6 * s + 1)
    bg = bg * (1 + ring * (Ff / np.maximum(Fc, 1e-3) - 1))[..., None]
    out = bg
    # ---------------- column
    if ac is not None:
        w3 = column_weights(ys, ac)
        if w3 is not None:
            wc, ws, wb = w3; sblur = gf(ys, 5 * s + 1e-3); mb = st["mb"] if st["mb"] is not None else .5
            ylc = np.clip(ys + p["col_local"] * (ys - sblur), 0, 1)
            ylb = np.clip(p["base_centre"] + p["base_k"] * (ys - mb) + p["col_local"] * (ys - sblur), .36, .68)
            cap = hf_gov(gmap(ylc, "capital"), p["detail"]["capital"], 1.2 * s + .3)
            sha = hf_gov(gmap(ylc, "shaft"), p["detail"]["shaft"], 1.2 * s + .3)
            bas = hf_gov(gmap(ylb, "base"), p["detail"]["base"], 1.2 * s + .3)
            # bronze ring around the column foot (base pixels close to the shaft)
            d = cv2.distanceTransform((ws < .5).astype(np.uint8), cv2.DIST_L2, 3); wd = np.clip(1 - d / (p["foot_px"] * s), 0, 1) ** 2 * wb
            lab = rgb2lab(bas); lab[..., 1] += p["foot_warm"][0] * wd; lab[..., 2] += p["foot_warm"][1] * wd; bas = lab2rgb(lab)
            cm = cap * wc[..., None] + sha * ws[..., None] + bas * wb[..., None]
            out = out * (1 - ac[..., None] * p["col_amount"]) + cm * (ac[..., None] * p["col_amount"])
    # ---------------- fragments / amphorae (per-object centred colours)
    fine = ys - gf(ys, 3 * s + 1e-3)
    for grp, names in GROUPS.items():
        for n in names:
            a_t = al.get(n); mo = st["mo"].get(n)
            if a_t is None or a_t.sum() < 50 or mo is None: continue
            core = gf(cv2.erode(a_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), 1.0)
            band = np.clip(cv2.dilate(a_t, np.ones((15, 15), np.uint8)) - cv2.erode(a_t, np.ones((15, 15), np.uint8)), 0, 1)
            a_t = core * (1 - band * smooth(np.clip((ys - (mo + .04)) / .05, 0, 1)))
            if float(a_t.sum()) > 60000: a_t = a_t * (1 - smooth(np.clip((ys - (mo + .07)) / .05, 0, 1)))
            ctr, k = (p["frag_centre"], p["frag_k"]) if grp == "frag" else (p["amph_centre"], p["amph_k"])
            ylo = np.clip(ctr + k * (ys - mo) + 1.8 * fine, .24, .58)
            rel = np.clip((gf(ys, 14 * s + 1e-3) - mo) * 9.0, -1, 1)
            if grp == "frag": mixv = np.clip(.50 - .35 * rel, .0, .85)[..., None]; tc = gmap(ylo, "frag_warm") * (1 - mixv) + gmap(ylo, "frag_olive") * mixv
            else: mixv = np.clip(.30 - .35 * rel, 0, .65)[..., None]; tc = gmap(ylo, "amph_t") * (1 - mixv) + gmap(ylo, "amph_o") * mixv
            tc = hf_gov(tc, p["detail"][grp], 1.2 * s + .3)
            col = .15 * out + .85 * tc; out = out * (1 - a_t[..., None]) + col * a_t[..., None]
    # ---------------- far / low-contrast background objects: class chroma with depth haze, mild luminance correction
    for n, cls in FAR.items():
        a_t = al.get(n); mo = st["mo"].get(n)
        if a_t is None or a_t.sum() < 30 or mo is None: continue
        bb = _bbox(a_t)
        if bb is None: continue
        a_c = gf(cv2.erode(a_t[bb], np.ones((3, 3), np.uint8)), 1.6); ysc = ys[bb]; fn = fine[bb]
        if cls == "shaft": tab, ctr, k = "shaft", .47, 2.0
        elif cls == "base": tab, ctr, k = "base", .54, 2.0
        elif cls == "frag": tab, ctr, k = None, p["frag_centre"], p["frag_k"]
        else: tab, ctr, k = None, p["amph_centre"], p["amph_k"]
        ylo = np.clip(ctr + k * (ysc - mo) + fn, .24, .68)
        if cls == "frag": mixv = .55; cc = gmap(ylo, "frag_warm") * (1 - mixv) + gmap(ylo, "frag_olive") * mixv
        elif cls == "amph": cc = gmap(ylo, "amph_t") * .7 + gmap(ylo, "amph_o") * .3
        else: cc = gmap(ylo, tab)
        lc, lb = rgb2lab(cc), rgb2lab(out[bb]); hz = p["far_haze"][n]
        lo = lb.copy(); lo[..., 0] = (1 - p["far_lum"]) * lb[..., 0] + p["far_lum"] * lc[..., 0]
        lo[..., 1:] = (1 - hz) * lc[..., 1:] + hz * lb[..., 1:]
        new = hf_gov(lab2rgb(lo), p["detail"]["far"], 1.2 * s + .3)
        out[bb] = out[bb] * (1 - a_c[..., None]) + new * a_c[..., None]
    return np.clip(out, 0, 1)
