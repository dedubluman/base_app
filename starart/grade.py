"""Cinematic grade derived from the (ungraded frame, graded reference) pair.

Global look  = cubic RGB polynomial (colour/tone) x smooth luminance gain field
               (vignette + soft pools of light that follow the subjects).
Regional looks = starfish -> natural vibrant pink, artifact -> bronze/ochre gold
                 with extra local contrast, both inside feathered SAM mattes.
All maths in float32 gamma-encoded RGB 0..1.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np

# ----------------------------------------------------------------- helpers
def feats(x: np.ndarray) -> np.ndarray:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return np.stack([np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, r * b, g * b,
                     r ** 3, g ** 3, b ** 3], 1)


def luma(x):
    return x @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def gain_basis(shape, star_a, art_a):
    """Basis maps for the log-gain field. star_a/art_a are 0..1 mattes (H,W)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w - 0.5, yy / h - 0.5
    r2 = (2 * u) ** 2 + (2 * v) ** 2
    return [np.ones_like(u), r2, _pool(star_a, 0.16 * w), _pool(art_a, 0.20 * w), u, v]


def _pool(m, sigma):
    """Soft pool of light: heavily blurred matte, normalised to peak 1."""
    g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    return g / max(float(g.max()), 1e-6) if g.max() > 0 else g


def fit_global(src, ref, bg, star_a, art_a, iters=6, ridge=1e-3):
    """src/ref float RGB (same size). Returns dict of params."""
    S = 3.0
    sb, rb = cv2.GaussianBlur(src, (0, 0), S), cv2.GaussianBlur(ref, (0, 0), S)
    B = gain_basis(src.shape[:2], star_a, art_a)
    idx = np.flatnonzero(bg.ravel())[::5]
    Bm = np.stack([b.ravel()[idx] for b in B], 1)
    X = feats(sb.reshape(-1, 3)[idx]); Y = rb.reshape(-1, 3)[idx]
    c = np.zeros(len(B))
    for it in range(iters):
        gain = np.exp(Bm @ c)[:, None]
        Wt = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ (Y / gain))
        P = np.clip(X @ Wt, 0.02, 1)
        t = np.log((luma(Y) + 0.02) / (luma(P) + 0.02))
        c = np.linalg.solve(Bm.T @ Bm + 1e-2 * np.eye(len(B)), Bm.T @ t)
        c[0] = np.clip(c[0], -0.5, 0.5)
    gain = np.exp(Bm @ c)[:, None]
    err = np.abs(np.clip(X @ Wt, 0, 1) * gain - Y).mean()
    return {"poly": Wt.tolist(), "gain_coef": c.tolist(), "fit_err_blurred": float(err)}


def apply_global(rgb, params, star_a, art_a, gain_strength=1.0):
    h, w = rgb.shape[:2]
    Wt = np.array(params["poly"], np.float32)
    # The polynomial was fitted on background colours only; saturated warm pixels (the starfish and its
    # fringe) are out of its training range and would explode to white. Pull them toward their own
    # luma before the transform so any fringe stays a plausible dark/teal colour.
    lab = _lab(rgb)
    C = cv2.GaussianBlur(np.hypot(lab[..., 1], lab[..., 2]), (0, 0), 0.8)
    wc = np.clip((C - 18.0) / 14.0, 0, 1)[..., None] * 0.9
    grey = np.repeat(luma(rgb)[..., None], 3, 2)
    safe = np.clip(rgb * (1 - wc) + grey * wc, 0, 1)
    out = np.clip(feats(safe.reshape(-1, 3)) @ Wt, 0, 1).reshape(h, w, 3)
    # The look has no red in the environment: compress any positive Lab a* (red/magenta) the fit lets
    # through on small saturated warm spots of the source (algae) so they cannot read as red specks.
    lo = _lab(out)
    lo[..., 1] = lo[..., 1] - 0.85 * np.maximum(lo[..., 1], 0)
    out = _rgb(lo)
    c = np.array(params["gain_coef"], np.float32)
    B = gain_basis((h, w), star_a, art_a)
    lg = sum(ci * bi for ci, bi in zip(c, B)) * gain_strength
    return out * np.clip(np.exp(lg), 0.35, 2.0)[..., None]


# ------------------------------------------------------------- regional looks
def _lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _rgb(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)


def local_contrast(L, sigmas, amounts, limit=14.0):
    """Multi-scale clarity on Lab L (0..100) with a soft limiter so strong
    edges cannot overshoot into halos."""
    out = L.copy()
    for s, a in zip(sigmas, amounts):
        d = L - cv2.GaussianBlur(L, (0, 0), s)
        out += a * limit * np.tanh(d / limit)
    return out


def grade_starfish(g_rgb, alpha, p, mu=None, cm=None):
    """g_rgb: globally graded frame. Rotates the starfish hue to a rich natural
    pink (keeps its luma texture + hue micro-variation) with controlled chroma."""
    m = alpha > 0.5
    if m.sum() < 20:
        return g_rgb
    lab = _lab(g_rgb)
    a, b, L = lab[..., 1] - 0, lab[..., 2] - 0, lab[..., 0]
    a, b = a - 0.0, b - 0.0   # OpenCV float Lab: a,b already centred on 0
    ang = np.arctan2(b, a); C = np.hypot(a, b)
    mu = np.arctan2(b[m].mean(), a[m].mean()) if mu is None else mu
    target = np.deg2rad(p["star_hue_deg"])
    d = np.angle(np.exp(1j * (ang - mu)))                    # per-pixel deviation
    new_ang = target + p["star_hue_keep"] * d
    cm = max(float(np.median(C[m])), 1.0) if cm is None else cm
    new_C = p["star_chroma"] * np.clip(C / cm, 0.55, 1.5) ** p["star_chroma_var"]
    Lm, Ls = float(L[m].mean()), float(L[m].std()) + 1e-3
    new_L = (L - Lm) * p["star_contrast"] + p["star_L"]
    new_L = local_contrast(new_L, (2.0,), (p["star_clarity"],), limit=10)
    out = lab.copy()
    out[..., 0] = new_L
    out[..., 1] = new_C * np.cos(new_ang)
    out[..., 2] = new_C * np.sin(new_ang)
    return _rgb(out)


def grade_artifact(g_rgb, alpha, p, w, Lm=None):
    """Gradient-map the artifact to bronze/ochre/stone-gold and add clarity.
    w = frame width (px) so blur radii scale with resolution."""
    m = alpha > 0.5
    if m.sum() < 50:
        return g_rgb
    lab = _lab(g_rgb)
    L = lab[..., 0]
    Lm = float(np.median(L[m])) if Lm is None else Lm
    s = w / 1080.0
    # normalise artifact luma around its own median -> consistent look as light changes
    L = cv2.GaussianBlur(L, (0, 0), 0.8 * s)            # keep sensor noise out of the clarity boost
    dL = L - Lm
    dL = np.where(dL < 0, dL * p["art_contrast_dark"], dL * p["art_contrast"])   # keep shadows from crushing
    Ln = dL + p["art_L"]
    Ln = local_contrast(Ln, (3 * s, 10 * s, 28 * s), p["art_clarity"], limit=16)
    fl = p["art_floor"]; Ln = fl + 5.0 * np.logaddexp(0, (Ln - fl) / 5.0)      # soft floor (no black speckle)
    Ln = np.clip(Ln, 2, 98)
    # tritone: shadow bronze-brown -> mid ochre -> highlight pale gold (Lab ab)
    t = np.clip((Ln - 15) / 70.0, 0, 1)
    sh, mi, hi = (np.array(p["art_ab_shadow"]), np.array(p["art_ab_mid"]), np.array(p["art_ab_high"]))
    t3 = t[..., None]
    ab = np.where(t3 < 0.5, sh + (mi - sh) * (t3 / 0.5), mi + (hi - mi) * ((t3 - 0.5) / 0.5))
    ab = ab * np.clip(Ln / 30.0, 0, 1)[..., None] ** 0.8   # fade chroma in deep shadow (no gamut speckle)
    keep = p["art_src_chroma_keep"]
    ab = ab * (1 - keep) + lab[..., 1:3] * keep
    out = np.dstack([Ln, ab[..., 0], ab[..., 1]])
    return _rgb(out)


def global_clarity(rgb, exclude_alpha, amount, w):
    """Higher micro-contrast on rock/seabed texture; soft-limited, luma only."""
    lab = _lab(rgb)
    L = lab[..., 0]
    s = w / 1080.0
    L2 = local_contrast(L, (1.6 * s, 6 * s), (amount, amount * 0.7), limit=8)
    lab[..., 0] = L + (L2 - L) * (1 - exclude_alpha)
    return _rgb(lab)


PARAMS = {
    # starfish: Lab hue ~ pink-magenta, matched to the reference starfish then nudged richer
    "star_hue_deg": 6.0, "star_hue_keep": 0.5, "star_chroma": 50.0, "star_chroma_var": 0.5,
    "star_contrast": 1.0, "star_L": 52.0, "star_clarity": 0.5,
    # artifact: bronze / ochre / stone-gold
    "art_contrast": 1.55, "art_contrast_dark": 1.1, "art_floor": 17.0, "art_L": 43.0, "art_clarity": (0.55, 0.8, 0.6),
    "art_ab_shadow": (3.0, 10.0), "art_ab_mid": (9.0, 30.0), "art_ab_high": (8.0, 46.0),
    "art_src_chroma_keep": 0.0,
    "clarity": 0.2,
}


def region_stats(rgb, star_a, art_a):
    """Per-frame measurements that normalise the regional looks (smoothed over time by the renderer)."""
    lab = _lab(rgb)
    out = {"art_Lm": np.nan, "star_mu": np.nan, "star_cm": np.nan}
    m = art_a > 0.5
    if m.sum() > 50:
        out["art_Lm"] = float(np.median(lab[..., 0][m]))
    m = star_a > 0.5
    if m.sum() > 20:
        a, b = lab[..., 1][m], lab[..., 2][m]
        out["star_mu"] = float(np.arctan2(b.mean(), a.mean()))
        out["star_cm"] = float(np.median(np.hypot(a, b)))
    return out


def prepare_mattes(rgb, star_raw, art_raw):
    """Stabilised mattes -> refined, edge-blended alphas (see refine.py)."""
    from . import refine as R
    star_a = R.refine_starfish(star_raw, rgb)
    art_a = R.refine_artifact(art_raw, rgb)
    return star_a, art_a, R.shadow_weight(rgb, art_a)


def render_frame(rgb, params, star_a, art_a, P, st=None, art_w=None):
    """rgb float 0..1 source frame; star_a/art_a already-feathered 0..1 mattes."""
    h, w = rgb.shape[:2]
    st = st or {}
    g = apply_global(rgb, params, star_a, art_a)
    g = global_clarity(g, np.clip(star_a + art_a, 0, 1), P["clarity"], w)
    out = g
    if star_a.max() > 0:   # regional looks start from SOURCE pixels: the bg-fitted polynomial is invalid for them
        from . import refine as R
        gs = grade_starfish(rgb, star_a, P, st.get("star_mu"), st.get("star_cm"))
        out = R.starfish_edge_pass(out, gs, star_a)
    if art_a.max() > 0:
        ga = grade_artifact(rgb, art_a, P, w, st.get("art_Lm"))
        ab = art_a if art_w is None else art_a * (1 - P.get("art_shadow_mix", 0.9) * (1 - art_w))
        out = out * (1 - ab[..., None]) + ga * ab[..., None]
    return np.clip(out, 0, 1)
