"""Diver grade: skin and gear get their own Lab transforms, fitted on the diver pixels of the two reference pairs (source -> graded photo).
  L', a', b' = linear in (L, a, b) + L^2; robust least squares.  SAND fit -> DEEP fit with the same smoothstep as the water.
Per frame the skin a*/b* median is pulled onto the (interpolated) reference skin median, offsets smoothed over ~1 s; L keeps its detail.
Gear keeps the reference darkness with reduced chroma (neutral).   python -m pipeline.diver --fit"""
import argparse, json, sys
import numpy as np, cv2
from .common import *
from . import look as LK, plan as PL, masks as MK
GEAR = ["shorts", "fin", "snorkel mask", "snorkel", "hair", "wristwatch"]; GEAR_CHROMA = .8; LIT = 1.0
to_lab, from_lab, ss = LK.to_lab, LK.from_lab, LK.ss


def feats(lab): L, a, b = (lab[..., 0] - 50) / 10, (lab[..., 1] + 16) / 5, (lab[..., 2] + 22) / 5; return np.stack([np.ones_like(L), L, a, b, L * L, np.maximum(L - 1.0, 0)], -1)          # last one: sunlit skin (source L > 60)


def fit_t(x, y, w, lam=2e-3, it=12):
    """robust (Huber) ridge fit of Lab -> Lab; quadratic term in L"""
    X = feats(x).astype(np.float64); C = np.zeros((6, 3))
    for c in range(3):
        use = [0, 1, 2, 3, 4, 5]; A = X[:, use]; r = np.ones(len(A))
        for _ in range(it):
            W = w * r; R = lam * len(A) * np.eye(len(use)); R[0, 0] = 0; q = np.linalg.solve((A * W[:, None]).T @ A + R, (A * W[:, None]).T @ y[:, c]); e = np.abs(A @ q - y[:, c]); r = np.minimum(1, 3.0 / np.maximum(e, 1e-6))
        C[use, c] = q
    return C


def apply_t(lab, C, rng):
    """inputs are clamped softly to the fitted L range (no wild extrapolation of the quadratic)"""
    l = lab.copy(); lo, hi = rng; l[..., 0] = np.clip(l[..., 0], lo, hi); o = feats(l) @ C.astype(np.float32); sl = np.maximum((float(C[1, 0]) + 2 * float(C[4, 0]) * (l[..., 0] - 50) / 10 + float(C[5, 0]) * (l[..., 0] > 60)) / 10, .3)
    o[..., 0] += (lab[..., 0] - l[..., 0]) * np.where(lab[..., 0] < lo, .6, .9) * sl; o[..., 0] = np.clip(o[..., 0], 1.0, 97); return o.astype(np.float32)


def small(m, i, w=LK.RW, h=LK.RH): r = PL.roi(i); f = np.zeros((PL.FH, PL.FW), np.float32); f[r[1]:r[3], r[0]:r[2]] = m; return cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)


def gear_prob(i, z=None):
    """soft union of the gear parts (ROI), a part counts from score .25 up; None parts skipped"""
    P = MK.parts(i, z); g = None
    for n in GEAR:
        m, s = P[n]
        if m is None or not len(s): continue
        g = m if g is None else np.maximum(g, m)
    return g, (P["skin"][0] if len(P["skin"][1]) else None)


# regions (1060x928 px of the reference frames) used for the skin targets of the brief
REG = {2: dict(chest=(532, 643, 552, 655), lit_arm=(500, 636, 588, 660)), 1: dict(chest=(533, 605, 559, 621), belly=(535, 627, 555, 639))}      # patches whose reference medians equal the brief's targets
TGT = {2: dict(chest=(47, 0, 2), lit_arm=(72, -4, 3)), 1: dict(chest=(29, -1, 5), belly=(29, -3, 2))}


def region(rk, name, sk, Lsrc=None):
    x0, y0, x1, y1 = REG[rk][name]; q = np.zeros_like(sk, bool); q[y0:y1, x0:x1] = True
    if name == "lit_arm": q[:, 529:561] = False                    # both arms without the torso
    return q & (sk > .8) & ((Lsrc > 60) if name == "lit_arm" and Lsrc is not None else True)


def maps(i):
    """final alpha and gear map of an anchor at the reference size"""
    return [small(cv2.imread(str(WORK / d / f"{i:04d}.png"), 0).astype(np.float32) / 255, i) for d in ("alpha", "gear")]


def fit(pairs=None, D=None):
    """D[rk] = Lab shift that clarity + contrast add on top of the diver grade (measured on the rendered anchor), taken out of the target"""
    out = {}
    for rk, nm in ((2, "sand"), (1, "deep")):
        i = ANCHORS[rk]; x, y, bad, bg, _ = pairs[rk] if pairs else LK.anchor_pair(rk); a, g = maps(i); a_in = cv2.erode(a, np.ones((3, 3), np.uint8)); sk = a_in * (1 - g); lx, ly = to_lab(x), to_lab(y); ly = ly - (D[rk] if D else 0)
        bub = speck_mask(x, .05, 3); ms = (sk > .85) & ~bub; mg = (a_in > .9) & (g > .85) & ~bub
        for n, m in (("skin", ms), ("gear", mg)):
            if rk == 2 and n == 'skin': q = region(2, 'lit_arm', sk, lx[..., 0]); ly = np.where(q[..., None], ly + LIT * (np.array(TGT[2]['lit_arm']) - np.median(to_lab(y)[q], 0)), ly)      # both arms differ in the photo: aim between it and the brief
            X, Y = lx[m], ly[m]; cnt, ed = np.histogram(X[:, 0], 20); w = 1 / np.sqrt(np.maximum(cnt[np.clip(np.digitize(X[:, 0], ed) - 1, 0, 19)], 5)); w *= (1 + 5 * region(2, 'lit_arm', sk, lx[..., 0])[m]) if (rk == 2 and n == 'skin') else 1; w *= (1 + 1.5 * region(rk, 'chest', sk)[m]) if n == 'skin' else 1; w /= w.mean(); C = fit_t(X, Y, w); rng = np.percentile(X[:, 0], [.5, 99.5]); P = apply_t(X, C, rng); e = deltaE2000(from_lab(P[None]), from_lab(Y[None])); out[f"{n}_{nm}"] = C; out[f"{n}_{nm}_rng"] = rng
            print(f"ref {rk} {n}: px {m.sum()} dE00 {e.mean():.2f} | median fit {np.median(P, 0).round(1)} ref {np.median(Y, 0).round(1)} | src L range {rng.round(1)}")
        o = apply_t(lx, out[f"skin_{nm}"], out[f"skin_{nm}_rng"]); out[f"med_{nm}"] = np.median(o[ms][:, 1:], 0)
        for r in REG[rk]: q = region(rk, r, sk, lx[..., 0]); print(f"   {r}: n {q.sum()} ours {np.median(o[q], 0).round(1)} ref {np.median(ly[q], 0).round(1)} brief {TGT[rk][r]}")
        # separability of skin and black gear in the source: red excess over the local water line
        lr = lambda m: np.log(np.maximum(x[m], .004)); f = lambda v: v[:, 0] - .5 * (v[:, 1] + v[:, 2]); u, v = f(lr(ms)), f(lr(mg)); t = np.concatenate([u, v]); r = t.argsort().argsort(); auc = (r[:len(u)].sum() - len(u) * (len(u) - 1) / 2) / (len(u) * len(v)); print("   log R/sqrt(GB): skin %.2f [%.2f..%.2f] gear %.2f [%.2f..%.2f] AUC %.3f | L AUC %.3f" % (np.median(u), *np.percentile(u, [5, 95]), np.median(v), *np.percentile(v, [5, 95]), auc, (np.concatenate([lx[ms][:, 0], lx[mg][:, 0]]).argsort().argsort()[:ms.sum()].sum() - ms.sum() * (ms.sum() - 1) / 2) / (ms.sum() * mg.sum())))
    np.savez(WORK / "diver.npz", **out)


def refit(it=3):
    """fit -> render both anchors -> measure what clarity + contrast did to the diver -> fit again"""
    from . import render916 as R9, check916 as CK
    pairs = {rk: LK.anchor_pair(rk) for rk in (2, 1)}; (WORK / "skin_off.json").unlink(missing_ok=True); D = None
    for k in range(it):
        fit(pairs, D); R = R9.Renderer(); D = {}
        for rk in (2, 1): i = ANCHORS[rk]; o = R.grade(i); a, _ = CK.on_ref_grid(o, R.cam[i]); b, ins = CK.on_ref_grid(R.pre, R.cam[i]); d = to_lab(a) - to_lab(b); d[~ins] = 0; D[rk] = d
    fit(pairs, D); R = R9.Renderer()
    for rk in (2, 1): CK.anchor(R.grade(ANCHORS[rk]), rk, pairs[rk])


def floor(v, knee, k):
    """soft lower limit: unchanged above the knee, never below knee - k"""
    return np.where(v < knee, knee - k * (1 - np.exp(-np.maximum(knee - v, 0) / k)), v)


class Diver:
    """skin + gear grade for any resolution; inputs are source RGB, soft alpha, soft gear probability"""
    def __init__(s):
        z = np.load(WORK / "diver.npz"); s.C = {k: z[k] for k in z.files}; p = WORK / "skin_off.json"; s.off = {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}

    def target(s, i): w = LK.w_deep(i); return (1 - w) * s.C["med_sand"] + w * s.C["med_deep"]

    def tr(s, lab, kind, i):
        w = LK.w_deep(i); o = 0
        for nm, ww in (("sand", 1 - w), ("deep", w)):
            if ww > 0: o = o + ww * apply_t(lab, s.C[f"{kind}_{nm}"], s.C[f"{kind}_{nm}_rng"])
        return o

    def skin(s, lab, i, off=None):
        o = s.tr(lab, "skin", i); d = s.off.get(i, (0, 0)) if off is None else off; o[..., 1] += d[0]; o[..., 2] += d[1]; L = o[..., 0]
        o[..., 0] = np.where(L > 76, 76 + 12 * (1 - np.exp(-np.maximum(L - 76, 0) / 12)), L)              # sunlit, wet skin rolls off instead of turning white
        o[..., 1] = np.minimum(floor(o[..., 1], -4.0, 3.5), 9); o[..., 2] = np.minimum(floor(o[..., 2], -2.0, 3.0), 14); return o          # shaded skin (lower legs) never turns teal; upper end = natural range of the references

    def gear(s, lab, i):
        o = s.tr(lab, "gear", i); o[..., 1:] *= GEAR_CHROMA; return o

    def grade(s, rgb, gearp, i):
        """diver RGB = skin and gear mixed by the soft gear probability"""
        lab = to_lab(rgb); g = ss(.25, .75, gearp)[..., None]; return from_lab(s.skin(lab, i)) * (1 - g) + from_lab(s.gear(lab, i)) * g


def offsets():
    """per-frame a*/b* offsets that bring the skin median onto the reference median, smoothed over ~1 s (Gaussian, robust)"""
    from scipy.ndimage import median_filter
    D = Diver(); D.off = {}; fr, dv, stat = [], [], []
    for i in PL.used():
        a = cv2.imread(str(WORK / "alpha" / f"{i:04d}.png"), 0)
        if a is None or (a > 200).sum() < 4000: continue
        g = cv2.imread(str(WORK / "gear" / f"{i:04d}.png"), 0); q = max(1, int(np.sqrt((a > 200).sum() / 12000))); m = (a > 235) & (g < 40); m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if m.sum() < 1500: continue
        x = load16(WORK / "roi" / f"{i:04d}.png")[m][::q]; o = D.skin(to_lab(x[None]), i, (0, 0))[0]; t = D.target(i); dv.append(t - np.median(o[:, 1:], 0)); fr.append(i); stat.append(np.median(o, 0))
    fr = np.array(fr); dv = np.array(dv); stat = np.array(stat); med = np.stack([median_filter(dv[:, k], 9, mode="nearest") for k in (0, 1)], 1); out = {}
    for i in range(936):
        w = np.exp(-.5 * ((fr - i) / 13.0) ** 2); near = np.abs(fr - i).min(); w = w if w.sum() > .3 else np.exp(-.5 * ((fr - i) / max(near, 13.0)) ** 2) + 1e-12; out[i] = (w[:, None] * med).sum(0) / w.sum()
    a0, a1 = ANCHORS[2], ANCHORS[1]; print("skin before normalisation: a* %.1f..%.1f b* %.1f..%.1f | offset at anchors" % (stat[:, 1].min(), stat[:, 1].max(), stat[:, 2].min(), stat[:, 2].max()), out[a0].round(1), out[a1].round(1), "| offset range", np.array(list(out.values())).min(0).round(1), np.array(list(out.values())).max(0).round(1))
    json.dump({str(k): v.tolist() for k, v in out.items()}, open(WORK / "skin_off.json", "w"))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--offsets", action="store_true"); a.add_argument("--fit", action="store_true"); a.add_argument("--refit", action="store_true"); a = a.parse_args(); cv2.setNumThreads(2); np.set_printoptions(suppress=True)
    if a.fit: fit()
    if a.refit: refit()
    if a.offsets: offsets()
