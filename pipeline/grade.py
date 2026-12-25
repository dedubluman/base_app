"""Full grade for one frame: dehaze -> 3D LUT -> clarity + contrast -> highlight split-tone -> skin secondary (-> vignette).
All float32; arrays are full-res (or any res: radii are given in 'frame widths' so they scale)."""
import json
import numpy as np, cv2
from .common import *
from . import dehaze as DZ
from .lut_fit import apply_lut, radius_map, Vignette


def to_lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def from_lab(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def local_std(y, r):
    m = box(y, r); v = box(y * y, r) - m * m
    return np.sqrt(np.maximum(v, 0))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


KEY_REF_W = 1060          # the key's speck/bubble gate is evaluated at ~this width (the anchor analysis scale)


def skin_key(lab, full_w=None):
    """Soft skin hue/saturation key on the (post-curve) Lab image, in [0,1]. It passes skin-like hue, chroma and
    luma, and rejects: black dive mask / shorts / snorkel / hair (L gate), near-white bubbles (L gate + bright specks
    from a white top-hat at ~1060 px scale), neutral gear (chroma floor) and the saturated yellow snorkel band
    (chroma ceiling). Water and rocks are never separated by this key, only by the alpha it is multiplied with."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    k = smoothstep((L - 15.0) / 6.0)                                        # not dark gear / hair
    k = k * (1.0 - smoothstep((L - 72.0) / 14.0) * (1.0 - smoothstep((C - 12.0) / 10.0)))   # not near-white (bright, low-chroma) bubbles / glare; lit skin keeps its chroma
    k = k * smoothstep((C - 2.5) / 2.5) * (1.0 - smoothstep((C - 22.0) / 8.0))
    k = k * smoothstep((h - 92.0) / 14.0) * (1.0 - smoothstep((h - 232.0) / 14.0))
    return (k * (1.0 - particle_gate(L, full_w))).astype(np.float32)


def particle_gate(L, full_w=None, thr=3.0, max_dim=9):
    """soft [0,1] map of small bright particles / bubbles: white top-hat on L (7x7, > thr L units) at ~1060 px width,
    keeping only COMPACT blobs (bbox <= max_dim px). Thin elongated bright structures (far arms, fingers) are
    connected bands larger than that and are not flagged."""
    H, W = L.shape
    f = max(1, int(round((full_w or W) / KEY_REF_W)))
    Ls = cv2.resize(L, (max(W // f, 1), max(H // f, 1)), interpolation=cv2.INTER_AREA) if f > 1 else L
    th = cv2.morphologyEx(Ls, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > thr
    n, lab, st, _ = cv2.connectedComponentsWithStats(th.astype(np.uint8), connectivity=8)
    small = np.zeros(n, np.uint8); small[1:] = (np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) <= max_dim)
    sp = cv2.dilate(small[lab], np.ones((5, 5), np.uint8)).astype(np.float32)
    sp = cv2.GaussianBlur(sp, (0, 0), 1.0)
    if f > 1:
        sp = cv2.resize(sp, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(sp, 0, 1)


def alpha_inside(alpha_d):
    """feathered alpha pulled inward: <= alpha everywhere, 0 below 0.25, so edge spill / halo gets no skin shift"""
    a = alpha_d.astype(np.float32) / 255.0 if alpha_d.dtype == np.uint8 else alpha_d.astype(np.float32)
    return a * smoothstep((a - 0.25) / 0.45)


def skin_weight(lab, alpha_d, full_w=None):
    return alpha_inside(alpha_d) * skin_key(lab, full_w)


D_REF = 0.55      # haze level at which the skin offset c*(D - D_REF) vanishes


def apply_skin(out, alpha_d, sk, full_w=None, dbar=None, far=None, return_w=False):
    """Lab affine x' = M x + o (fitted so the graded skin matches the reference skin mean and spread on both anchors),
    blended in by w = alpha_inside x skin_key. Applied as an RGB delta so the Lab round trip adds no bias elsewhere."""
    lab = to_lab(out)
    w = skin_weight(lab, alpha_d, full_w)
    M = np.array(sk["M"], np.float32); o_ = np.array(sk["o"], np.float32)
    tgt = lab @ M.T + o_
    if dbar is not None and "c" in sk:      # per-frame haze-dependent offset: the reference warms skin however hazy it is
        lo, hi = sk.get("drange", (0.0, 1.0))                              # never extrapolate beyond the two fitted anchors
        tgt = tgt + (float(np.clip(dbar, lo, hi)) - D_REF) * np.array(sk["c"], np.float32)
    if far is not None and far["phi"] > 0 and "far_target" in sk:
        # far segment: a*/b* only. Normalise the frame's own key-weighted mean (mu) onto the reference skin mean for this haze
        # level (interpolated between the two anchors), keep the fitted slope; delta = closed-loop residual (floor / clip).
        # Luminance (tgt[..., 0]) keeps the fitted mapping above.
        ft = sk["far_target"]
        u = float(np.clip((float(dbar) - ft["d"][0]) / (ft["d"][1] - ft["d"][0]), 0.0, 1.0)) if dbar is not None else 1.0
        T = (1 - u) * np.array(ft["ab"][0], np.float32) + u * np.array(ft["ab"][1], np.float32)
        slope = np.array([M[1, 1], M[2, 2]], np.float32)
        far_ab = T + slope * (lab[..., 1:3] - np.array(far["mu"], np.float32)) + np.array(far["delta"], np.float32)
        ph = float(far["phi"])
        tgt[..., 1:3] = (1 - ph) * tgt[..., 1:3] + ph * far_ab
    if "a_floor" in sk:                      # skin is never green: soft floor on the target a* (identity well above it)
        af = float(sk["a_floor"]); tgt[..., 1] = af + 1.5 * np.logaddexp(0.0, (tgt[..., 1] - af) / 1.5)
    lab2 = lab + w[..., None] * (tgt - lab)
    res = np.clip(out + (from_lab(lab2) - from_lab(lab)), 0, 1)
    return (res, w) if return_w else res


def split_tone(out, sp):
    """gentle highlight split-tone: a,b offsets weighted by smoothstep(L; l0..l1); shadows (L < l0) untouched"""
    lab = to_lab(out)
    w = smoothstep((lab[..., 0] - sp["l0"]) / (sp["l1"] - sp["l0"]))
    lab2 = lab.copy(); lab2[..., 1] += sp["da"] * w; lab2[..., 2] += sp["db"] * w
    return np.clip(out + (from_lab(lab2) - from_lab(lab)), 0, 1)


def clarity(y, k, sigma_frac=0.018, frame_w=None):
    """Midtone-weighted large-radius local contrast on luma (edge-aware base via guided filter at 1/4 res)."""
    if k == 0:
        return y
    H, W = y.shape
    f = 4
    ys = cv2.resize(y, (W // f, H // f), interpolation=cv2.INTER_AREA)
    r = max(4, int(sigma_frac * (frame_w or W) / f))
    base = guided_filter(ys, ys, r, 2.5e-3)
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    detail = y - base
    wgt = np.exp(-((y - 0.28) / 0.28) ** 2)
    return y + k * wgt * detail


def scurve(y, s, pivot=0.30):
    """Gentle S-curve around `pivot` (blend of identity and a logistic curve normalised to [0,1])."""
    if s == 0:
        return y
    kk = 6.0
    f = lambda v: 1 / (1 + np.exp(-kk * (v - pivot)))
    f0, f1 = f(0.0), f(1.0)
    ys = (f(y) - f0) / (f1 - f0)
    return (1 - s) * y + s * ys


def grade(rgb, A, D, P, alpha_d=None, roi=None, full_hw=None, dbar=None, far=None):
    """rgb: denoised frame (float32 RGB). P: params dict. Returns graded float32.
    The look = dehaze + paired-reference LUT + clarity/S-curve + highlight split-tone (all global); the only mask-driven
    step is the skin Lab correction = soft alpha (pulled inward) x skin hue/sat key - nothing is mask-driven on water or rocks."""
    H, W = rgb.shape[:2]
    Hf, Wf = full_hw if full_hw is not None else (H, W)
    dh = DZ.apply(rgb, A, D, P["omega"], roi=roi, full_hw=(Hf, Wf))
    out = apply_lut(dh, P["lut"])
    # ---------------- clarity + contrast on luma only
    y0 = luma(out)
    y1 = scurve(clarity(y0, P["clarity"], frame_w=Wf), P["contrast"])
    ratio = (np.maximum(y1, 0) + 1e-4) / (y0 + 1e-4)
    out = np.clip(out * np.clip(ratio, 0, 4)[..., None], 0, 1)
    if P.get("split"):
        out = split_tone(out, P["split"])
    sec = P.get("secondary")
    if sec and alpha_d is not None:
        out = apply_skin(out, alpha_d, sec["skin"], full_w=Wf, dbar=dbar, far=far)
    return out.astype(np.float32)


def apply_vignette(rgb, V):
    r = radius_map(*rgb.shape[:2])
    return rgb * V.gain(r)[..., None]
