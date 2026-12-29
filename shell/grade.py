"""look model: per region transform (look.py) + luminance-dependent b term for the shell zones"""
import json
from shell.base import *
from shell import look as K
from shell.masks import lab, ss, sdf
ZN = ("bed", "rock", "bowl", "aper", "rim", "crust")
SPEC = dict(bed="scene", rock="scene", bowl="lum", aper="lum", rim="lum", crust="lum")
def feats(C, kind):
    f = K.feats(C, kind == "scene")
    if kind == "lum": L, b = C[..., 0] / 50, C[..., 2] / 20; f = np.concatenate([f, np.stack([L * L, L * b, np.maximum(L - .3, 0)], -1)], -1)
    return f.astype(np.float32)
def fit(P, kind, lam=1e-4, bias=1.):
    """P = [(raw_lab, ref_lab, w)]; both pairs count alike"""
    F, T, Wt, A_ = [], [], [], []; n = [max((w > .5).sum(), 1) for _, _, w in P]
    for k, (A, B, w) in enumerate(P): A_.append(A[w > .5])
    lo, hi = np.percentile(np.concatenate(A_), [.2, 99.8], axis=0)
    for k, (A, B, w) in enumerate(P): q = w > .5; C = np.clip(A[q], lo, hi); F.append(feats(C, kind)); T.append(B[q] - np.c_[A[q][:, 0] - C[:, 0], np.zeros((q.sum(), 2))]); Wt.append(np.full(q.sum(), (max(n) / n[k]) ** .5 * bias ** k, np.float32))
    F, T, w = np.concatenate(F).astype(np.float64), np.concatenate(T).astype(np.float64), np.concatenate(Wt)[:, None]
    M = None
    for it in range(4):         # robust: compression specks and mis-registered edges count less
        r = 1. if M is None else 1 / (1 + (np.linalg.norm(T - F @ M, axis=1, keepdims=True) / 6) ** 2); q = w * r; M = np.linalg.solve(F.T @ (F * q) + lam * q.sum() * np.eye(F.shape[1]), F.T @ (T * q))
    return M.astype(np.float32), lo.astype(np.float32), hi.astype(np.float32)
def apply(A, m, kind):
    M, lo, hi = m; C = np.clip(A, lo, hi).astype(np.float32); o = feats(C, kind) @ M; o[..., 0] = np.clip(o[..., 0] + A[..., 0] - C[..., 0], 0, 97); return o.astype(np.float32)
def spread(P, m, kind, k):
    """least squares pulls towards the mean: give back part of the a, b spread (k = 1: the reference's), keep the mean"""
    M, lo, hi = m; p = np.concatenate([apply(A[w > .5], m, kind) for A, B, w in P]); r = np.concatenate([B[w > .5] for A, B, w in P]); M = M.copy()
    for c in (0, 1, 2): g = 1 + k * (max(r[:, c].std() / p[:, c].std(), 1) - 1); M[:, c] *= g; M[0, c] += (1 - g) * p[:, c].mean()
    return M, lo, hi
def save(models, gains): np.savez(WORK / "look.npz", gains=json.dumps(gains), **{f"{k}_{n}": v for k, m in models.items() for n, v in zip("Mlh", m)})
def load_look(): d = np.load(WORK / "look.npz"); return {k: tuple(d[f"{k}_{n}"] for n in "Mlh") for k in ZN}, json.loads(str(d["gains"]))
REFPX = 3.623          # source px per reference px
def detail(L, W, raw, gains, s):
    """edge-aware clarity in the three reference bands (sigma .6-2, 2-6, 6-18 px at 1060 px width) + haze-weighted boost on the bed. s = source px per output px"""
    q = REFPX / s; lo = L; g = {k: 0. for k in range(3)}; SHN = ("bowl", "aper", "rim", "crust"); sh = np.clip(sum(W[k] for k in SHN), 0, 1)
    r = blur(raw[..., 0], 6 * q); hz = ss(.75, .35, r / np.maximum(blur(np.maximum(raw[..., 1], raw[..., 2]), 6 * q), 1e-3)); out = L.copy(); prev = L; de = np.abs(sdf(sh > .5)) if (sh > .5).any() else np.full(L.shape, 99.)
    for k, sg in enumerate((2, 6, 18)):
        sm = guided_L(L, sg * q); b = prev - sm; prev = sm; G = 1 + (gains["bed"][k] - 1) * W["bed"] + (gains["rock"][k] - 1) * W["rock"] + (gains["shell"][k] - 1) * sh + gains.get("haze", 0) * hz * W["bed"] * (k > 0); lim = 8.; out += (G - 1) * ss(1., (5., 14., 30.)[k], de) * lim * np.tanh(b / lim)      # no clarity across the shell outline: no halo
    fade = ss(1., 8., L); return np.clip(L + (out - L) * fade, 0, 97)
def guided_L(L, sg):
    f = max(int(sg // 4), 1); h, w = L.shape; a = cv2.resize(L, (w // f, h // f), interpolation=cv2.INTER_AREA) if f > 1 else L; r = max(int(round(sg / f * 1.2)), 1); o = guided(a, a, r, 14. ** 2); o = blur(o, sg / f * .5); return cv2.resize(o, (w, h), interpolation=cv2.INTER_LINEAR) if f > 1 else o
def unmix(x, W, kb=(0., 3.)):
    """edge pixels mix shell and surroundings (optics, motion blur, codec). The surroundings never see shell light and the other way round: x = a F + (1 - a) B in a narrow ring; F and B are graded apart"""
    K, Rb = kb; rg = 9 + K * Rb; S = np.clip(1 - W["bed"] - W["rock"], 0, 1); ys, xs = np.nonzero(S > .5)
    if not len(ys): return x, x, x, W
    q = np.s_[max(ys.min() - 40, 0):ys.max() + 40, max(xs.min() - 40, 0):xs.max() + 40]; c, s = x[q], S[q]; d = sdf(s > .5); nb = lambda m, sg: blur(c * m[..., None], sg) / np.maximum(blur(m, sg), 1e-4)[..., None]
    out = (d < -rg).astype(np.float32); inn = (d > 3 + .5 * K * Rb).astype(np.float32); B = nb(out, 5. + .5 * K * Rb); F = nb(inn, 4. + .5 * K * Rb); D = F - B; a = ((c - B) * D).sum(-1) / ((D * D).sum(-1) + .03 ** 2); a = np.clip(blur(a.astype(np.float32), .8), 0, 1); ring = ss(-rg, -rg + 3, d) * ss(.05, .13, blur(np.sqrt((D * D).sum(-1)), 2.))       # only where shell and surroundings really differ
    al = np.where(d > 0, s, np.maximum(s, ring * ss(.25, .95, a) * ss(-6. - .4 * K * Rb, -1., d))); near = (d <= 0) & (d > -rg); con = np.where(d > 0, 1., np.maximum(ss(-3.2, -1.2, d), ring * ss(.05, .22, a))).astype(np.float32)[..., None]; bg = x.copy(); bg[q] = c * (1 - con) + B * con
    fg = x.copy(); fo = ss(1.5, -.5, d)[..., None]; fg[q] = c * (1 - fo) + F * fo      # outside the outline the shell side continues with its own colour
    al = blur(al.astype(np.float32), .01 + .12 * K * Rb); S2 = S.copy(); S2[q] = al; Z = {}; SHN = ("bowl", "aper", "rim", "crust"); t = {k: blur(W[k][q], 2.) for k in SHN}; tt = sum(t.values()) + 1e-5
    for k in SHN: v = W[k].copy(); v[q] = np.where(s > .5, W[k][q] / np.maximum(s, 1e-3), t[k] / tt) * al; Z[k] = v
    r = W["rock"] / np.maximum(W["rock"] + W["bed"], 1e-3); r2 = r.copy(); w_ = (d < -1.5).astype(np.float32); r2[q] = np.where(d < -1.5, r[q], blur(r[q] * w_, 4.) / np.maximum(blur(w_, 4.), 1e-4)); r2 = np.clip(r2, 0, 1); Z["rock"] = (1 - S2) * r2; Z["bed"] = (1 - S2) * (1 - r2); 
    # smeared bowl border: x = a F + (1 - a) B again; each side is graded with its own share of the light
    bw = fg
    if K > .02:
        ab = np.clip(Z["bowl"][q] / np.maximum(S2[q], 1e-3), 0, 1); c2 = fg[q]; n2 = lambda m: blur(c2 * m[..., None], Rb) / np.maximum(blur(m, Rb), 1e-4)[..., None]; iF, iB = ((ab > .97) & (S2[q] > .9)).astype(np.float32), ((ab < .03) & (S2[q] > .9)).astype(np.float32); D2 = (n2(iF) - n2(iB)) * (ss(.02, .2, blur(iF, Rb)) * ss(.02, .2, blur(iB, Rb)) * ss(.02, .4, K))[..., None]; bw = fg.copy(); bw[q] = np.clip(c2 + (1 - ab)[..., None] * D2, 0, 1); fg = fg.copy(); fg[q] = np.clip(c2 - ab[..., None] * D2, 0, 1)
    return fg, bg, bw, Z
def render(raw, W, models, gains, s, kb=(0., 3.)):
    """raw rgb, W = {zone: weight}, sum 1 -> graded rgb"""
    raw, bg, bw, W = unmix(raw, W, kb); A = lab(raw); Ab = lab(bg); Aw = lab(bw) if bw is not raw else A; o = np.zeros_like(A)
    for k in ZN:
        w = W[k]; ys, xs = np.nonzero(w > 1e-3)
        if not len(ys): continue
        q = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; o[q] += w[q][..., None] * apply((Ab if k in ('bed', 'rock') else Aw if k == 'bowl' else A)[q], models[k], SPEC[k])
    o[..., 0] = detail(o[..., 0], W, raw, gains, s); return K.rgb(o)
