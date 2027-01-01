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
def unleak(c, d, r2, rmax=13, sg=11.):
    """shell light in the first px outside the outline: excess over the same surface further out, per 1 px ring and locally along the outline. Only what grows towards the outline counts, measured from the outermost rings, so the correction starts at zero and never draws a line; the texture of the stone stays"""
    out = c.copy(); h, w = d.shape; f = 2; z = lambda v: cv2.resize(v, (w // f, h // f), interpolation=cv2.INTER_AREA); Z = lambda v: cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR); cls = r2 > .5; dd = np.clip(-d, 0, rmax); rem = {}
    for nm, k in (("r", cls), ("b", ~cls)):
        far = (k & (d < -rmax - 1) & (d > -rmax - 16)).astype(np.float32); rem[nm] = np.zeros_like(c)
        if far.sum() < 50: continue
        wf = blur(z(far), sg / f); B = Z(blur(z(c * far[..., None]), sg / f) / np.maximum(wf, 1e-4)[..., None]); have = Z((wf > .02).astype(np.float32)); E = (c - B) * have[..., None]; es = []
        for q in range(rmax + 1):
            m = (k & (d <= -q) & (d > -q - 1)).astype(np.float32); wm = blur(z(m), sg / f); es.append(blur(z(E * m[..., None]), sg / f) / np.maximum(wm, 2e-3)[..., None])
        e = np.stack(es)
        for _ in range(2): e = np.concatenate([.75 * e[:1] + .25 * e[1:2], .25 * e[:-2] + .5 * e[1:-1] + .25 * e[2:], .75 * e[-1:] + .25 * e[-2:-1]])
        e = np.maximum(e - np.minimum.accumulate(e[::-1], 0)[::-1] - .002, 0)      # no ring brighter than the rings outside it: nothing to remove at the outermost one, no bump left behind
        for q in range(rmax + 1): t = np.clip(1 - np.abs(dd - q), 0, 1)[..., None]; rem[nm] += t * Z(e[q].astype(np.float32))
    v = r2[..., None] if r2.dtype != bool else cls[..., None].astype(np.float32); return np.where((d <= 0)[..., None], np.clip(c - rem["r"] * v - rem["b"] * (1 - v), 0, 1), c).astype(np.float32)
def layers(raw, W, models, gains, s, kb, p):
    """raw rgb, W = {zone: weight}, s = source px per output px, kb = (smear, blur px of the bowl border), p = entry of plan2: off = outline shift outwards, inside / far = strength of the far-shell mix inside / at the outline (mix = its share of rock look inside, lift = L added to the crust there), sharp = 0..1 -> shell_px, scene_px, hard mask, rock share, info"""
    off, inner, band, sharp, MX = p["off"], p["inside"], p["far"], p["sharp"], p.get("mix", .35); K, Rb = kb; S = np.clip(1 - W["bed"] - W["rock"], 0, 1); d0 = blur(sdf(S > .5).astype(np.float32), .8); m = d0 > -off; ys, xs = np.nonzero(m); pd = 48; q = np.s_[max(ys.min() - pd, 0):ys.max() + pd, max(xs.min() - pd, 0):xs.max() + pd]; d = sdf(m).astype(np.float32); dq = d[q]
    # rock share of the scene, continued under the shell. rf: what lies there (the shadow between shell and stone is stone), r2: share of the rock look
    r = (W["rock"] / np.maximum(W["rock"] + W["bed"], 1e-3)).astype(np.float32); st, ow = p.get("strip", 0.), p.get("own", 1.); rf = rl = r
    if st > 0 or ow < 1:      # contact shadow around the shell: the rock mask of a frame ends at it (then it takes the bed look, darker and cooler, as in the reference) or runs on to the shell; which one flips from frame to frame, so its strength follows the plan instead
        a = np.s_[max(ys.min() - 90, 0):ys.max() + 90, max(xs.min() - 90, 0):xs.max() + 90]; b_ = ((r[a] > .5) | m[a])[::2, ::2].astype(np.uint8); b_ = cv2.copyMakeBorder(b_, 32, 32, 32, 32, cv2.BORDER_REPLICATE); b_ = cv2.morphologyEx(b_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))[32:-32, 32:-32]; g_ = (cv2.resize(b_, (r[a].shape[1], r[a].shape[0]), interpolation=cv2.INTER_NEAREST) > 0) & (d[a] > -40); rf = r.copy(); rf[a] = np.maximum(r[a], blur(g_.astype(np.float32), 1.5) * (d[a] > -42)); rl = ow * r + (1 - ow) * rf * (1 - st * .92 * ss(22., 3., -d) * (d <= 0))
    def under(r):
        ok = (d < -2).astype(np.float32); r2 = r.copy(); r2[q] = np.where(dq < -2, r[q], blur(r[q] * ok[q], 5.) / np.maximum(blur(ok[q], 5.), 1e-4)); fillw = blur(ok[q], 5.) < 1e-3
        if fillw.any(): v = cv2.resize(blur(cv2.resize(r[q] * ok[q], None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), 9.) / np.maximum(blur(cv2.resize(ok[q], None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA), 9.), 1e-4), (dq.shape[1], dq.shape[0])); r2[q] = np.where(fillw, v, r2[q])
        return np.clip(r2, 0, 1)
    r2 = under(rl); rf = r2 if rf is rl else under(rf)
    # scene layer (motion blur carries the light of the far shell further out)
    bg = raw.copy(); bg[q] = unleak(raw[q], dq, blur(rf[q], 1.5), rmax=int(round(13 + 9 * K * band))); Ab = lab(bg); sc = r2[..., None] * apply(Ab, models["rock"], "scene") + (1 - r2[..., None]) * apply(Ab, models["bed"], "scene"); g = {k: ([1 + (v[0] - 1) * sharp, 1 + (v[1] - 1) * sharp, v[2]] if k != "haze" else v) for k, v in gains.items()}
    sc[..., 0] = detail2(sc[..., 0], dict(bed=1 - r2, rock=r2), raw, g, s, d)
    if p.get("dim", 0.) > .02: dm = p["dim"] * ss(10., 4., -dq) * (dq <= 0) * ss(0., 30., sc[q][..., 0]); sc[q] = np.concatenate([(sc[q][..., 0] - dm)[..., None], sc[q][..., 1:]], -1)      # contact shadow (plan2: dim)
    # shell layer: zone weights continued outside; the bowl keeps a few px away from the outline, that lip is rim
    A = lab(raw[q]); Z = {k: W[k][q] / np.maximum(S[q], 1e-3) for k in SHN}; hard = (S[q] > .5) & (d0[q] > .5); hf = hard.astype(np.float32); n1, n2 = blur(hf, 2.5), blur(hf, 9.); Z = {k: np.where(hard, v, np.where(n1 > .02, blur(v * hf, 2.5) / np.maximum(n1, 1e-4), blur(v * hf, 9.) / np.maximum(n2, 1e-4))).astype(np.float32) for k, v in Z.items()}
    lb = p.get("lip", ss(0., .25, band)); w0, w1 = 1.2 + 1.3 * lb, 3.2 + 3.3 * lb; keep = ss(w0, w1, dq); lip = Z["bowl"] * (1 - keep); Z["bowl"] = Z["bowl"] * keep; Z["rim"] = Z["rim"] + lip; t = sum(Z.values()) + 1e-5; Z = {k: v / t for k, v in Z.items()}
    if inner > 0:      # sharp far frames: the dark border of the bowl is rim, not bowl (the warm look burns it to a brown-orange ring)
        bo = Z["bowl"] > .5; core = bo & (dq > 6)
        if core.sum() > 200: db = sdf(bo); med = np.median(A[..., 0][core & (db > 6)]) if (core & (db > 6)).sum() > 100 else np.median(A[..., 0][core]); mv = Z["bowl"] * inner * (1 - ss(.05, .5, K)) * ss(10., 3., db) * ss(.82, .64, blur(A[..., 0], .6) / med); Z["bowl"] = Z["bowl"] - mv; Z["rim"] = Z["rim"] + mv
    raws = raw[q]; Aw = A; Ar = A
    if K > .02:      # smeared bowl border: x = a F + (1 - a) B, each side graded with its own share of the light
        ab = np.clip(Z["bowl"], 0, 1); n_ = lambda mm: blur(raws * mm[..., None], Rb) / np.maximum(blur(mm, Rb), 1e-4)[..., None]; iF, iB = ((ab > .97) & (dq > 1)).astype(np.float32), ((ab < .03) & (dq > 1)).astype(np.float32); D2 = (n_(iF) - n_(iB)) * (ss(.02, .2, blur(iF, Rb)) * ss(.02, .2, blur(iB, Rb)) * ss(.02, .4, K))[..., None]; Aw = lab(np.clip(raws + (1 - ab)[..., None] * D2, 0, 1)); Ar = lab(np.clip(raws - ab[..., None] * D2, 0, 1))
    Al = Ar.copy(); Al[..., 0] = np.where(lip > .02, np.minimum(Al[..., 0], 30 + (Al[..., 0] - 30) * (1 - np.clip(lip * 1.5, 0, 1))), Al[..., 0])      # bowl light smeared over the lip is not rim colour
    G_ = {k: apply(Aw if k == "bowl" else Al if k == "rim" else Ar, models[k], SPEC[k]) for k in SHN}
    if inner > 0 or band > 0:      # far shell: part of the rock look on crust and rim only
        # colour: share of the rock look on the same pixel. brightness: only the coarse level moves towards the stone around, the crust keeps its own texture (a cap on single pixels would turn it into fog)
        rk = apply(Ar if K > .02 else A, models["rock"], "scene"); Lr = fill(sc[q], ((d < -8) & (d > -26))[q], 14.)[..., 0]; bd = Z["bowl"] + Z["aper"] > .5; dbw = -sdf(bd) if bd.any() else np.full(dq.shape, 99.)
        e = ss(14., 0., dq) * (.35 + .65 * ss(1., 9., dbw)); mix = np.clip(MX * inner + (max(.80, MX) * band - MX * inner) * e, 0, 1).astype(np.float32); wz = np.clip(Z["crust"] + Z["rim"], 0, 1) * (dq > -3); up_ = p.get("lift", 0.) * inner * (1 - ss(14., 0., dq))
        for k in ("crust", "rim"):
            g_ = G_[k]; low = blur(g_[..., 0] * wz, 9.) / np.maximum(blur(wz, 9.), 1e-3); low = np.where(blur(wz, 9.) > .02, low, g_[..., 0]); L_ = low + (Lr - low) * mix + (g_[..., 0] - low) * (1 - .35 * mix) + up_; G_[k] = np.concatenate([L_[..., None], g_[..., 1:] + (rk[..., 1:] - g_[..., 1:]) * mix[..., None]], -1).astype(np.float32)
    o = sum(Z[k][..., None] * G_[k] for k in SHN).astype(np.float32); o[..., 0] = detail2(o[..., 0], dict(shell=np.ones_like(dq)), raws, g, s, dq); sh = sc.copy(); sh[q] = o; info = dict(rho=p["rho"], Z=Z, q=q, d=d, rf=rf); return K_rgb(sh), K_rgb(sc), m.astype(np.uint8), r2, info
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
    a, b, m, r2, info = layers(raw, W, models, gains, s, kb, p); return join(a, b, m, info["rf"], info["rho"]), m, r2, info
