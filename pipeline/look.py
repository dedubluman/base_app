"""Background look: dehaze -> fitted look (3D LUT + smooth Lab field) -> clarity -> contrast.
Three looks solved from registered pixel pairs: SAND (reference 2), DEEP (reference 1 below the surface line), SURFACE (reference 1
above it; its field is indexed by the distance above the surface line, so the copper follows the line, not the frame).
All functions take the full-frame coordinates (X, Y in 3840x3360 px) of every pixel, so they work on whole frames and on output crops.
    python -m pipeline.look --dehaze     (per-frame haze maps from the proxies, fixed veiling light)
    python -m pipeline.look --fit"""
import argparse, json, sys, time
import numpy as np, cv2
from .common import *
from . import plan as PL
from .lut_fit import fit_lut, apply_lut, balance_weights
RW, RH = 1060, 928; FW, FH = PL.FW, PL.FH
OMEGA, T0 = .35, .45
CL = dict(k=.38, r=.016, surf=.12, water=.04)                       # clarity: strength, radius (frame widths), floors for surface / open water
CONTRAST = .05
FEATHER = .03                                                         # border at the surface line, fraction of frame height
DMAX = .37                                                            # height of the fitted surface field above the line (fraction of frame height)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1))
def to_lab(x): return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
def from_lab(x): return np.clip(cv2.cvtColor(x.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
def w_deep(i): return float(ss(14.3, 22.0, i / PL.FPS))              # SAND -> DEEP below the line
def grid_xy(w=RW, h=RH): x, y = np.meshgrid((np.arange(w, dtype=np.float32) + .5) * FW / w - .5, (np.arange(h, dtype=np.float32) + .5) * FH / h - .5); return x, y
def samp(m, X, Y, sx, sy, inter=cv2.INTER_LINEAR):                    # small map covering [0,sx]x[0,sy] sampled at X, Y
    h, w = m.shape[:2]; return cv2.remap(m.astype(np.float32), ((X + .5) * w / sx - .5).astype(np.float32), ((Y + .5) * h / sy - .5).astype(np.float32), inter, borderMode=cv2.BORDER_REPLICATE)
LINE = lambda: {int(k): v for k, v in json.loads((WORK / "line.json").read_text()).items()}


# ------------------------------------------------------------------ dehaze
def haze_ratio(s, A, valid):
    k = np.ones((7, 7), np.uint8); D = np.clip(cv2.erode(np.minimum(s[..., 1] / A[1], s[..., 2] / A[2]).astype(np.float32), k), 0, 1); v = valid.astype(np.float32)
    n, d = cv2.GaussianBlur(D * v, (0, 0), 9), cv2.GaussianBlur(v, (0, 0), 9); D = np.where(v > 0, D, n / np.maximum(d, 1e-3)).astype(np.float32)
    return np.clip(guided_filter(luma(s).astype(np.float32), D, 8, 1e-3), 0, 1)


def valid_mask(i, line, w, h, below=True):
    v = np.ones((h, w), bool); b = PL.box_at(i); p = 60; v[int(max(b[1] - p, 0) * h / FH):int((b[3] + p) * h / FH) + 1, int((b[0] - p) * w / FW):int((b[2] + p) * w / FW) + 1] = False
    if below: v[:max(int((line + .02) * h), 0)] = False
    return v


def dehaze_maps():
    P = np.load(WORK / "proxy.npy", mmap_mode="r"); L = LINE(); w, h = 320, 280; A = {}
    sm = lambda i: cv2.resize(P[i], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    for name, i in (("sand", ANCHORS[2]), ("deep", ANCHORS[1])):       # veiling light: open water just under the top / the line, fixed per look
        s = sm(i); v = valid_mask(i, L[i], w, h); dark = cv2.erode(np.minimum(s[..., 1], s[..., 2]), np.ones((7, 7), np.uint8)); y0 = int(max(L[i], 0) * h)
        z = np.zeros((h, w), bool); z[y0 + 8:y0 + 8 + int(.25 * h)] = True; q = v & z; t = np.quantile(dark[q], .8); A[name] = np.median(s[q & (dark >= t)], 0)
    D = np.zeros((936, h, w), np.float16)
    for i in range(936):
        a = (1 - w_deep(i)) * A["sand"] + w_deep(i) * A["deep"]; D[i] = haze_ratio(sm(i), a, valid_mask(i, L[i], w, h, below=False))
    from scipy.ndimage import gaussian_filter1d
    D = gaussian_filter1d(D.astype(np.float32), 5, axis=0, mode="nearest"); np.savez(WORK / "haze.npz", D=D.astype(np.float16), A_sand=A["sand"], A_deep=A["deep"]); print("veiling light", {k: v.round(3).tolist() for k, v in A.items()}, "D mean", D.mean().round(3))


class Look:
    def __init__(s, path="look.npz"):
        z = np.load(WORK / "haze.npz"); s.D = z["D"]; s.A = {"sand": z["A_sand"], "deep": z["A_deep"]}; s.line = LINE()
        if path and (WORK / path).exists():
            z = np.load(WORK / path); s.lut = {k: z["lut_" + k] for k in ("sand", "deep", "surf")}; s.F = {k: z["F_" + k] for k in ("sand", "deep", "surf")}; s.yhi = float(z["yhi"]); s.cap = z["cap"] if "cap" in z.files else None

    def above(s, i, Y):
        """1 above the surface line, 0 below, feathered; and d = distance above the line (fraction of H)"""
        d = s.line[i] - (Y + .5) / FH; return ss(-FEATHER / 2, FEATHER / 2, d), d

    def dehaze(s, rgb, X, Y, i):
        up, _ = s.above(i, Y); wd = w_deep(i); A = ((1 - wd) * s.A["sand"] + wd * s.A["deep"]).astype(np.float32)
        t = np.clip(1 - OMEGA * (1 - up) * samp(s.D[i].astype(np.float32), X, Y, FW, FH), T0, 1)[..., None]; return np.clip((rgb - A) / t + A, 0, 1).astype(np.float32)

    def field(s, name, X, Y, d=None):
        return samp(s.F[name], X, np.clip(d, 0, DMAX) * 1000 - .5, FW, DMAX * 1000) if name == "surf" else samp(s.F[name], X, Y, FW, FH)

    def one(s, x, name, X, Y, d=None):
        lab = to_lab(apply_lut(x, s.lut[name])); f = s.field(name, X, Y, d); f = f * np.stack([ss(0, 12, lab[..., 0])] + [np.ones_like(f[..., 0])] * 2, -1)       # no crushing of near-blacks
        return lab + f

    def limit(s, lab, d):
        """never warmer than reference 1 at the same distance above the line: soft ceiling on a* and b* (the reference's own 95th percentile)"""
        if s.cap is None: return lab
        o = lab.copy(); x = np.clip(d, 0, DMAX) / DMAX * len(s.cap) - .5
        for c, k in ((1, 4.0), (2, 6.0)): t = np.interp(x, np.arange(len(s.cap)), s.cap[:, c - 1]).astype(np.float32) - k; v = lab[..., c]; o[..., c] = np.where(v > t, t + k * (1 - np.exp(-np.maximum(v - t, 0) / k)), v)
        return o

    def highlights(s, lab, y):
        """beyond the fitted source range the look is not extrapolated: roll off to a soft warm white"""
        w = ss(s.yhi, min(s.yhi + .16, 1.0), y); L = lab[..., 0] + w * np.maximum(93 - lab[..., 0], 0) * .75
        return np.stack([L, lab[..., 1] * (1 - w) + 1.5 * w, lab[..., 2] * (1 - w) + 5 * w], -1)

    def base(s, rgb, X, Y, i):
        """dehaze + fitted looks -> RGB, 'up' weight"""
        x = s.dehaze(rgb, X, Y, i); up, d = s.above(i, Y); wd = w_deep(i); out = np.zeros_like(x); lab = None
        if up.min() < 1:
            lab = s.one(x, "sand", X, Y) if wd < 1 else 0
            if wd > 0: lab = (1 - wd) * lab + wd * s.one(x, "deep", X, Y)
        if up.max() > 0:
            su = s.highlights(s.limit(s.one(x, "surf", X, Y, d), d), luma(rgb)); lab = su if lab is None else lab + up[..., None] * (su - lab)
        return from_lab(lab), up

    def texture(s, rgb, X, Y, i, k, al=None):
        """0..1: sand / reef / diver texture, ~0 on open water and vertical light rays (needs vertical AND horizontal structure). k = source px per pixel"""
        q = max(1, int(round(8 / k))); y = cv2.resize(luma(rgb).astype(np.float32), (max(rgb.shape[1] // q, 2), max(rgb.shape[0] // q, 2)), interpolation=cv2.INTER_AREA); f = FW / (k * q)      # f = frame width in small px
        g = cv2.GaussianBlur(y, (0, 0), max(.0025 * f, .6)); w = np.ones_like(y) if al is None or al.max() < .02 else 1 - cv2.dilate((cv2.resize(al, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_AREA) > .02).astype(np.float32), np.ones((5, 5), np.uint8)); b = lambda v: cv2.GaussianBlur(v, (0, 0), .022 * f); n = np.maximum(b(w), .02)      # the diver's own edges are no background texture
        ex, ey = b(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) * w) / n, b(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)) * w) / n
        return cv2.resize(ss(.006, .022, np.minimum(ex, ey) * f / 480), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def finish(s, out, tex, up, k):
        """clarity (luma, large radius, edge-aware base) weighted by texture, then a gentle fixed S-curve"""
        y = luma(out).astype(np.float32); q = 4; ys = cv2.resize(y, (y.shape[1] // q, y.shape[0] // q), interpolation=cv2.INTER_AREA); r = max(3, int(CL["r"] * FW / k / q))
        b = cv2.resize(guided_filter(ys, ys, r, 4e-3), (y.shape[1], y.shape[0]), interpolation=cv2.INTER_CUBIC); w = np.maximum((1 - up) * np.maximum(tex, CL["water"]), up * CL["surf"])
        y1 = y + CL["k"] * w * (y - b) * np.exp(-((y - .32) / .36) ** 2); f = lambda v: 1 / (1 + np.exp(-6 * (v - .3))); y1 = (1 - CONTRAST) * y1 + CONTRAST * (f(y1) - f(0)) / (f(1) - f(0))
        return np.clip(out * np.clip((np.maximum(y1, 0) + 1e-3) / (y + 1e-3), .3, 3)[..., None], 0, 1)

    def background(s, rgb, X, Y, i, k, tex=None):
        out, up = s.base(rgb, X, Y, i); tex = s.texture(rgb, X, Y, i, k) if tex is None else tex; return s.finish(out, tex, up, k)


# ------------------------------------------------------------------ fit
def anchor_pair(k):
    """(source anchor 1060x928, graded reference warped onto it, valid background mask)"""
    i = ANCHORS[k]; x = cv2.resize(load16(WORK / f"anchor_{i}.png"), (RW, RH), interpolation=cv2.INTER_AREA); y = cv2.imread(str(REPO / f"input/ref_graded_{k}.jpg"))[:, :, ::-1].astype(np.float32) / 255
    def hp(a): g = luma(a).astype(np.float32); h = g - cv2.GaussianBlur(g, (0, 0), 14); return h / (np.sqrt(cv2.GaussianBlur(h * h, (0, 0), 40)) + 2e-3)
    a, b = cv2.GaussianBlur(hp(x), (0, 0), 1.2), cv2.GaussianBlur(hp(y), (0, 0), 1.2); M = np.eye(3, dtype=np.float32); crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)
    cc, M = cv2.findTransformECC(a, b, M, cv2.MOTION_HOMOGRAPHY, crit, None, 5); c = np.array([[0, 0, 1], [RW, 0, 1], [0, RH, 1], [RW, RH, 1]], float) @ M.T; c = c[:, :2] / c[:, 2:]
    print(f"ref {k}: ECC cc {cc:.4f}, corner shifts px", np.abs(c - np.array([[0, 0], [RW, 0], [0, RH], [RW, RH]])).max(1).round(2))
    y = np.clip(cv2.warpPerspective(y, M, (RW, RH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 1); L = LINE()
    bad = speck_mask(x, .03, 3) | speck_mask(y, .03, 3); g = lambda z: np.hypot(cv2.Sobel(luma(cv2.GaussianBlur(z, (0, 0), 1)), cv2.CV_32F, 1, 0), cv2.Sobel(luma(cv2.GaussianBlur(z, (0, 0), 1)), cv2.CV_32F, 0, 1)); gx, gy = g(x), g(y)
    bad |= (gx > np.percentile(gx, 95)) | (gy > np.percentile(gy, 95)); bad = cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return x, y, bad, valid_mask(i, L[i], RW, RH, below=False), M


def smooth_field(res, w, s):
    n = [cv2.GaussianBlur(np.dstack([res * w[..., None], w]), (0, 0), z, borderType=cv2.BORDER_REPLICATE if False else cv2.BORDER_REFLECT) for z in (s, 3 * s)]; f = [m[..., :3] / np.maximum(m[..., 3:], 1e-6) for m in n]
    a = ss(.02, .15, n[0][..., 3])[..., None]; return a * f[0] + (1 - a) * f[1]


def fit():
    S = Look(path=None); S.lut, S.F, S.yhi = {}, {}, 1.0; X, Y = grid_xy(); rng = np.random.default_rng(0); sig = .10 * RW; pairs = {}; k = FW / RW; rep = {}
    for name, rk in (("sand", 2), ("deep", 1), ("surf", 1)):
        i = ANCHORS[rk]; pairs[rk] = pairs.get(rk) or anchor_pair(rk); x0, y, bad, bg, _ = pairs[rk]; x = S.dehaze(x0, X, Y, i); up, d = S.above(i, Y)
        reg = np.ones_like(bg) if name == "sand" else (d < -.004 if name == "deep" else d > .004); ok = reg & bg & ~bad; w = ok.astype(np.float32); laby = to_lab(y); idx = np.flatnonzero(ok.ravel()); sel = rng.choice(idx, min(200000, len(idx)), replace=False)
        F = np.zeros((RH, RW, 3), np.float32); gain = np.stack([np.ones((RH, RW), np.float32)] * 3, -1)
        for it in range(4):
            tgt = from_lab(laby - F * gain); S.lut[name] = fit_lut(x.reshape(-1, 3)[sel], tgt.reshape(-1, 3)[sel], balance_weights(x.reshape(-1, 3)[sel]), 3e-2, 1e-3, deg=2)
            lp = to_lab(apply_lut(x, S.lut[name])); gain[..., 0] = ss(0, 12, lp[..., 0]); F = smooth_field(laby - lp, w, sig)
        if name == "surf":                                         # resample the field to (x, distance above the line)
            nd = 74; dd = (np.arange(nd) + .5) / nd * DMAX; yy = (S.line[i] - dd) * RH - .5; mx, my = np.meshgrid(np.arange(0, RW, 10, dtype=np.float32) + 4.5, yy.astype(np.float32)); S.F[name] = cv2.remap(F, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            S.yhi = float(np.percentile(luma(x0)[ok], 99.7))
        else: S.F[name] = cv2.resize(F, (106, 93), interpolation=cv2.INTER_AREA)
    for it in range(3):                                            # absorb the low-frequency shift that clarity + contrast add
        for name, rk in (("sand", 2), ("deep", 1), ("surf", 1)):
            i = ANCHORS[rk]; x0, y, bad, bg, _ = pairs[rk]; out = S.background(x0, X, Y, i, k); up, d = S.above(i, Y); reg = np.ones_like(bg) if name == "sand" else (d < -.015 if name == "deep" else d > .015)
            r = smooth_field(to_lab(y) - to_lab(out), (reg & bg & ~bad).astype(np.float32), sig)
            if name == "surf": S.F[name] = S.F[name] + cv2.remap(r, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else: S.F[name] = S.F[name] + cv2.resize(r, (106, 93), interpolation=cv2.INTER_AREA)
    np.savez(WORK / "look.npz", **{"lut_" + n: S.lut[n] for n in S.lut}, **{"F_" + n: S.F[n] for n in S.F}, yhi=S.yhi); report(S, pairs)


def fit_cap(nd=74):
    """a*, b* ceilings of the copper surface as a function of the distance above the line, from reference 1 (highlights excluded)"""
    from scipy.ndimage import gaussian_filter1d
    pr = anchor_pair(1); lab = to_lab(cv2.GaussianBlur(pr[1], (0, 0), 1.0)); X, Y = grid_xy(); d = LINE()[ANCHORS[1]] - (Y + .5) / FH; c = np.zeros((nd, 2)); ok = lab[..., 0] < 80
    for k in range(nd): m = ok & (np.abs(d - (k + .5) / nd * DMAX) < .012); c[k] = np.percentile(lab[m][:, 1:], 95, axis=0) if m.sum() > 300 else np.nan
    for j in (0, 1): v = c[:, j]; g = np.isfinite(v); c[:, j] = gaussian_filter1d(np.maximum.accumulate(np.interp(np.arange(nd), np.flatnonzero(g), v[g])), 2.5, mode="nearest")
    z = dict(np.load(WORK / "look.npz")); z["cap"] = c.astype(np.float32); np.savez(WORK / "look.npz", **z); print("cap (d, a, b):", [(round((k + .5) / nd * DMAX, 2), *c[k].round(1)) for k in range(4, nd, 10)])


def report(S, pairs):
    X, Y = grid_xy(); k = FW / RW
    for rk in (2, 1):
        i = ANCHORS[rk]; x0, y, bad, bg, _ = pairs[rk]; out = S.background(x0, X, Y, i, k); base = S.base(x0, X, Y, i)[0]; up, d = S.above(i, Y); de, db = deltaE2000(out, y), deltaE2000(base, y); lo, lr = to_lab(out), to_lab(y); np.save(WORK / f"anchor_look_{rk}.npy", out)
        if rk == 2: print("SAND dE00 mean %.2f (p95 %.2f) | before clarity %.2f" % (de[bg].mean(), np.percentile(de[bg], 95), db[bg].mean()))
        else:
            q = bg & (d < -.015); print("DEEP dE00 mean %.2f (p95 %.2f) | before clarity %.2f" % (de[q].mean(), np.percentile(de[q], 95), db[q].mean())); q = bg & (d > .015); print("SURFACE dE00 mean %.2f, yhi %.3f" % (de[q].mean(), S.yhi))
            med = lambda a, m: np.median(a[m], 0).round(1)
            for nm, m in (("top left", (Y < .06 * FH) & (X < .25 * FW)), ("top right", (Y < .06 * FH) & (X > .75 * FW)), ("above line", (d > .02) & (d < .05))): print("  ", nm, "ours", med(lo, m & bg), "ref", med(lr, m & bg))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--dehaze", action="store_true"); a.add_argument("--fit", action="store_true"); a.add_argument("--cap", action="store_true"); a = a.parse_args(); cv2.setNumThreads(4)
    if a.dehaze: dehaze_maps()
    if a.fit: fit()
    if a.fit or a.cap: fit_cap(); report(Look(), {rk: anchor_pair(rk) for rk in (2, 1)})
