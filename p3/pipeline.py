"""Frame pipeline: uniform pre-clean -> PRIMARY LUT (stateless) -> [secondaries] -> static vignette.  All float32, no quantisation inside."""
import sys, json; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from p3.primary import *; from p3.color import *; from p3.rd import *
TH = json.load(open("/home/user/base_app/p3/primary_params.json"))
OPT = dict(chroma_sigma=3.0, luma_eps=3e-4, luma_r=5, luma_mix=1.0, detail=1.0, detail_hi=0.6, hi_lo=0.64, hi_hi=0.74, detail_sigma=1.2, vig=0.666, vert=0.053, vig_r0=0.226, vig_r1=1.595)
def guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); bf = lambda a: cv2.boxFilter(a, -1, k, normalize=True, borderType=cv2.BORDER_REFLECT)
    mI, mp = bf(I), bf(p); cov = bf(I * p) - mI * mp; var = bf(I * I) - mI * mI; a = cov / (var + eps); b = mp - a * mI
    return bf(a) * I + bf(b)
def preclean(x, o):
    """uniform (no masks): chroma blur + edge-aware luma deblock; fine detail re-injected uniformly with gain o['detail']."""
    y = x @ W709; cb, cr = x[..., 2] - y, x[..., 0] - y
    if o["chroma_sigma"] > 0: cb = cv2.GaussianBlur(cb, (0, 0), o["chroma_sigma"]); cr = cv2.GaussianBlur(cr, (0, 0), o["chroma_sigma"])
    ys = guided(y, y, o["luma_r"], o["luma_eps"]); ys = y + o["luma_mix"] * (ys - y)
    hf = y - ys; hf = cv2.GaussianBlur(hf, (0, 0), o["detail_sigma"]) if o["detail_sigma"] > 0 else hf     # keep the grain band, drop pixel noise
    t = np.clip((ys - o['hi_lo']) / (o['hi_hi'] - o['hi_lo']), 0, 1); t = t * t * (3 - 2 * t); yo = ys + o['detail'] * (1 + (o['detail_hi'] - 1) * t) * hf; cg = (y - 0.2126 * cr - 0.0722 * cb - 0.2126 * 0 ) # placeholder not used
    r = yo + cr; b = yo + cb; g = (yo - 0.2126 * r - 0.0722 * b) / 0.7152
    return np.stack([r, g, b], -1)
def vignette(h, w, o):
    yy, xx = np.mgrid[:h, :w].astype(np.float32); u = (xx - w / 2) / (w / 2); v = (yy - h / 2) / (h / 2); r = np.sqrt(u * u + (0.8 * v) ** 2)
    t = np.clip((r - o["vig_r0"]) / (o["vig_r1"] - o["vig_r0"]), 0, 1); t = t * t * (3 - 2 * t); return ((1 - o["vig"] * t) * (1 + o["vert"] * (0.5 - yy / h)))[..., None].astype(np.float32)
def rfloor(y, f=0.075, eps=0.035):
    """soft red-channel floor (applied last, smooth, leaves R > f+2*eps untouched): keeps R >= ~19/255 in the deepest teal edges instead of 0."""
    r = y[..., 0]; y = y.copy(); y[..., 0] = (r + f + np.sqrt((r - f) ** 2 + eps ** 2)) / 2; return y
def render(x, lut, o=OPT, sec=None, primary_only=False, ctx=None):
    """x float32 RGB 0..1 (H,W,3) ORIGINAL -> float32 0..1"""
    xc = preclean(x, o); y = apply_lut(np.clip(xc, 0, 1), lut)
    if sec is not None and not primary_only: y = sec(y, x, ctx)
    return np.clip(rfloor(y * vignette(*x.shape[:2], o)), 0, 1)
if __name__ == "__main__": pass
