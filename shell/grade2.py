"""v2 picture: the fitted looks of v1 on two clean layers. shell layer = shell looks on every pixel near the outline, scene layer = rock / bed looks on every pixel after the shell light that leaks over the outline has been taken out of the raw picture; both joined by edgefix.recompose.
far shell: crust and rim take over part of the rock look so that they melt into the stone; sharpening follows the measured sharpness of the frame"""
from shell.grade import *
from shell.edgefix import recompose, fill, ell, bl
SHN = ("bowl", "aper", "rim", "crust")
nblur = lambda v, m, s: blur(v * m[..., None], s) / np.maximum(blur(m, s), 1e-4)[..., None]
def edge_offset(raw, d, rk):
    """how far (px) the raw brightness edge lies outside the mask outline (median over the outline on rock), and the light left at each distance"""
    L = lab(blur(raw, .6))[..., 0]; far = (rk & (d < -13) & (d > -24)).astype(np.float32); w = blur(far, 12); B = blur(L * far, 12) / np.maximum(w, 1e-3); ok = (w > .05); e = L - B; md = lambda a, b, q: float(np.median(e[(d <= a) & (d > b) & q])) if ((d <= a) & (d > b) & q).sum() > 25 else np.nan
    o = np.array([md(-a, -a - 1.01, rk & ok) for a in range(0, 9)]); i = np.array([md(a + 1.01, a, ok & (d > 0)) for a in range(0, 6)]); step = np.nanmedian(i[2:5]); y = np.r_[i[2::-1], o]; x = np.r_[-2.5, -1.5, -.5, np.arange(9) + .5]
    if not np.isfinite(step) or step < 1.2 or not np.isfinite(y).all(): return np.nan, o
    q = np.flatnonzero((y[:-1] >= step / 2) & (y[1:] < step / 2)); return (float(np.interp(-step / 2, [-y[q[0]], -y[q[0] + 1]], [x[q[0]], x[q[0] + 1]])) if len(q) else np.nan), o
def unleak(c, d, cls, rmax=9, sg=11.):
    """shell light in the first px outside the outline: mean excess over the same surface further out, per 1 px ring and locally along the outline; the texture of the stone stays"""
    out = c.copy(); h, w = d.shape; f = 2; z = lambda v: cv2.resize(v, (w // f, h // f), interpolation=cv2.INTER_AREA); Z = lambda v: cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
    for k in (cls, ~cls):
        far = (k & (d < -rmax - 2) & (d > -rmax - 16)).astype(np.float32)
        if far.sum() < 50: continue
        wf = blur(z(far), sg / f); B = Z(blur(z(c * far[..., None]), sg / f) / np.maximum(wf, 1e-4)[..., None]); have = Z(wf) > .02; E = (c - B) * have[..., None]; prev = None; L = np.zeros_like(c)
        for q in range(rmax, -1, -1):
            m = (k & (d <= -q) & (d > -q - 1) if q else k & (d <= 0) & (d > -1)).astype(np.float32); wm = blur(z(m), sg / f); e = blur(z(E * m[..., None]), sg / f) / np.maximum(wm, 1e-4)[..., None]; e = np.where((wm > 2e-3)[..., None], np.maximum(e, 0), 0)
            if prev is not None: e = np.maximum(e, prev)
            else: base = e; e = np.zeros_like(e)
            prev = e; L += Z(e) * m[..., None]
        out = np.where(k[..., None], np.clip(c - L, 0, 1), out)
    return out.astype(np.float32)
def layers(raw, W, models, gains, s, kb, p):
    """raw rgb, W = {zone: weight}, s = source px per output px, kb = (smear, blur px of the bowl border), p = entry of plan2: off = outline shift outwards, inside / far = strength of the far-shell mix inside / at the outline (mix = its share of rock look inside, lift = L added to the crust there), sharp = 0..1 -> shell_px, scene_px, hard mask, rock share, info"""
    off, inner, band, sharp, MX = p["off"], p["inside"], p["far"], p["sharp"], p.get("mix", .35); K, Rb = kb; S = np.clip(1 - W["bed"] - W["rock"], 0, 1); d0 = blur(sdf(S > .5).astype(np.float32), .8); m = d0 > -off; ys, xs = np.nonzero(m); pd = 48; q = np.s_[max(ys.min() - pd, 0):ys.max() + pd, max(xs.min() - pd, 0):xs.max() + pd]; d = sdf(m).astype(np.float32); dq = d[q]
    # rock share of the scene, continued under the shell
    r = W["rock"] / np.maximum(W["rock"] + W["bed"], 1e-3); ok = (d < -2).astype(np.float32); r2 = r.copy(); r2[q] = np.where(dq < -2, r[q], blur(r[q] * ok[q], 5.) / np.maximum(blur(ok[q], 5.), 1e-4)); fillw = blur(ok[q], 5.) < 1e-3
    if fillw.any(): v = cv2.resize(blur(cv2.resize(r[q] * ok[q], None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), 9.) / np.maximum(blur(cv2.resize(ok[q], None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), 9.), 1e-4), (dq.shape[1], dq.shape[0])); r2[q] = np.where(fillw, v, r2[q])
    r2 = np.clip(r2, 0, 1)
    # scene layer
    bg = raw.copy(); bg[q] = unleak(raw[q], dq, r2[q] > .5); Ab = lab(bg); sc = r2[..., None] * apply(Ab, models["rock"], "scene") + (1 - r2[..., None]) * apply(Ab, models["bed"], "scene"); g = {k: ([1 + (v[0] - 1) * sharp, 1 + (v[1] - 1) * sharp, v[2]] if k != "haze" else v) for k, v in gains.items()}
    sc[..., 0] = detail2(sc[..., 0], dict(bed=1 - r2, rock=r2), raw, g, s, d)
    # shell layer: zone weights continued outside; the bowl keeps a few px away from the outline, that lip is rim
    A = lab(raw[q]); Z = {k: W[k][q] / np.maximum(S[q], 1e-3) for k in SHN}; hard = (S[q] > .5) & (d0[q] > .5); hf = hard.astype(np.float32); n1, n2 = blur(hf, 2.5), blur(hf, 9.); Z = {k: np.where(hard, v, np.where(n1 > .02, blur(v * hf, 2.5) / np.maximum(n1, 1e-4), blur(v * hf, 9.) / np.maximum(n2, 1e-4))).astype(np.float32) for k, v in Z.items()}
    w0, w1 = 1.2 + 1.3 * band, 3.2 + 3.3 * band; keep = ss(w0, w1, dq); lip = Z["bowl"] * (1 - keep); Z["bowl"] = Z["bowl"] * keep; Z["rim"] = Z["rim"] + lip; t = sum(Z.values()) + 1e-5; Z = {k: v / t for k, v in Z.items()}
    raws = raw[q]; Aw = A; Ar = A
    if K > .02:      # smeared bowl border: x = a F + (1 - a) B, each side graded with its own share of the light
        ab = np.clip(Z["bowl"], 0, 1); n_ = lambda mm: blur(raws * mm[..., None], Rb) / np.maximum(blur(mm, Rb), 1e-4)[..., None]; iF, iB = ((ab > .97) & (dq > 1)).astype(np.float32), ((ab < .03) & (dq > 1)).astype(np.float32); D2 = (n_(iF) - n_(iB)) * (ss(.02, .2, blur(iF, Rb)) * ss(.02, .2, blur(iB, Rb)) * ss(.02, .4, K))[..., None]; Aw = lab(np.clip(raws + (1 - ab)[..., None] * D2, 0, 1)); Ar = lab(np.clip(raws - ab[..., None] * D2, 0, 1))
    Al = Ar.copy(); Al[..., 0] = np.where(lip > .02, np.minimum(Al[..., 0], 30 + (Al[..., 0] - 30) * (1 - np.clip(lip * 1.5, 0, 1))), Al[..., 0])      # bowl light smeared over the lip is not rim colour
    G_ = {k: apply(Aw if k == "bowl" else Al if k == "rim" else Ar, models[k], SPEC[k]) for k in SHN}
    if inner > 0 or band > 0:      # far shell: part of the rock look on crust and rim only
        rk = apply(Ar if K > .02 else A, models["rock"], "scene"); ring = ((d < -8) & (d > -26))[q].astype(np.float32); Lr = blur(sc[q][..., 0] * ring, 14.) / np.maximum(blur(ring, 14.), 1e-4); Lr = np.where(blur(ring, 14.) > 1e-3, Lr, np.median(sc[q][..., 0][ring > 0]) if ring.any() else 50.); rk[..., 0] = np.minimum(rk[..., 0], np.maximum(Lr + 1., 0)); dbw = -sdf(Z["bowl"] + Z["aper"] > .5) if (Z["bowl"] + Z["aper"] > .5).any() else np.full(dq.shape, 99.)
        e = ss(14., 0., dq) * (.35 + .65 * ss(1., 9., dbw)); mix = np.clip(MX * inner + (max(.80, MX) * band - MX * inner) * e, 0, 1)[..., None].astype(np.float32); G_["crust"] = G_["crust"] * (1 - mix) + rk * mix; G_["rim"] = G_["rim"] * (1 - mix) + rk * mix
        for k in ("crust", "rim"): G_[k][..., 0] += p.get("lift", 0.) * inner * (1 - ss(14., 0., dq))
    o = sum(Z[k][..., None] * G_[k] for k in SHN).astype(np.float32); o[..., 0] = detail2(o[..., 0], dict(shell=np.ones_like(dq)), raws, g, s, dq); sh = sc.copy(); sh[q] = o; info = dict(rho=p["rho"], Z=Z, q=q, d=d); return K_rgb(sh), K_rgb(sc), m.astype(np.uint8), r2, info
K_rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
def detail2(L, W, raw, gains, s, d):
    """grade.detail on one layer; same strengths, same distance to the outline as in v1"""
    qx = REFPX / s; out = L.copy(); prev = L; de = np.abs(d); hz = 0
    if "bed" in W: r = blur(raw[..., 0], 6 * qx); hz = ss(.75, .35, r / np.maximum(blur(np.maximum(raw[..., 1], raw[..., 2]), 6 * qx), 1e-3))
    for k, sg in enumerate((2, 6, 18)):
        sm = guided_L(L, sg * qx); b = prev - sm; prev = sm; G = 1 + sum((gains[n][k] - 1) * w for n, w in W.items()) + (gains.get("haze", 0) * hz * W["bed"] * (k > 0) if "bed" in W else 0); lim = 8.; out += (G - 1) * ss(1., (5., 14., 30.)[k], de) * lim * np.tanh(b / lim)
    return np.clip(L + (out - L) * ss(1., 8., L), 0, 97)
def join(shell_px, scene_px, m, r2, rho):
    """recompose, with the fill of the scene taken from stone where the outline runs over stone and from the bed where it runs over the bed"""
    ys, xs = np.nonzero(m); p = 40; q = np.s_[max(ys.min() - p, 0):ys.max() + p, max(xs.min() - p, 0):xs.max() + p]; a, b, mm, r = shell_px[q], scene_px[q], m[q], r2[q]; rk = (r > .5).astype(np.uint8); out = scene_px.copy(); y = None
    if rk.any(): y = recompose(a, b, mm, rho, rk)
    if (1 - rk).any(): z = recompose(a, b, mm, rho, 1 - rk); w = np.clip((r - .5) * 1. + .5, 0, 1)[..., None]; w = blur(rk.astype(np.float32), 1.5)[..., None]; y = z if y is None else y * w + z * (1 - w)
    out[q] = y; return np.clip(out, 0, 1).astype(np.float32)
def render(raw, W, models, gains, s, kb, p):
    """-> graded picture, hard shell mask, rock share, info"""
    a, b, m, r2, info = layers(raw, W, models, gains, s, kb, p); return join(a, b, m, r2, info["rho"]), m, r2, info
