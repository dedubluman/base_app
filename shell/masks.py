"""SAM logits -> full-resolution soft masks in the stored crop (CW x CH). zones(i) -> dict rock, shell (float 0-1) and win + inner weights bowl, aper, rim, crust (sum 1) inside the close-up window"""
from shell.base import *
LG = lambda a: a.astype(np.float32) / 8
def up(z, w, h, s=1.): 
    """288 logits -> w x h, bicubic, light pre-blur against the grid"""
    return cv2.resize(blur(z, s) if s else z, (w, h), interpolation=cv2.INTER_CUBIC)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def solid(m, holes=True):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = lab == (1 + st[1:, 4].argmax()) if n > 1 else m
    if holes:
        n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4); e = set(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]].tolist())
        for k in range(1, n):
            if k not in e: m = m | (lab == k)
    return m
def sdf(m): a = m.astype(np.uint8); return cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)
def smear(cl, m):
    """0 = sharp .. 1 = motion-smeared: fine against coarse gradient energy along the worst direction inside the shell"""
    y = np.sqrt(np.clip(luma(cl), 0, 1)).astype(np.float32); m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; g = lambda s: (cv2.Sobel(blur(y, s), cv2.CV_32F, 1, 0)[m], cv2.Sobel(blur(y, s), cv2.CV_32F, 0, 1)[m]); a, b = g(1.), g(5.); r = min(np.sqrt(((a[0] * c + a[1] * t) ** 2).mean() / max(((b[0] * c + b[1] * t) ** 2).mean(), 1e-12)) for c, t in ((np.cos(q), np.sin(q)) for q in np.radians(np.arange(0, 180, 15)))); return float(ss(1.55, 1.16, r))
def load(i):
    p = WORK / f"sam_fix/{i:04d}.npz"; return dict(np.load(p if p.exists() else WORK / f"sam/{i:04d}.npz"))
def zones(i, x=None, o=None):
    o = load(i) if o is None else o; x = den(i) if x is None else x; X0, Y0, ww, hh = o["win"]; cl = x[Y0:Y0 + hh, X0:X0 + ww]; g = np.sqrt(np.clip(luma(cl), 0, 1)).astype(np.float32); cell = ww / 288
    # shell outline: SAM edge (mean of the two passes), pulled to the picture edge by a guided filter, limited to a few px around SAM
    z = up(.5 * (np.clip(LG(o["shell"]), -8, 8) + np.clip(LG(o["shell2"]), -8, 8)), ww, hh); m = solid(z > 0); d = sdf(m); lim = np.clip(1.1 * cell, 2., 5.); r = int(round(np.clip(1.6 * cell, 3, 8)))
    ch = np.stack([g, 4 * (cl[..., 0] - luma(cl)), 4 * (cl[..., 2] - luma(cl))], -1).astype(np.float32); gf = guided(blur(g, .6), m.astype(np.float32), r, 2e-4); gf = np.where(d > lim, 1., np.where(d < -lim, 0., gf)); m2 = solid(gf > .5); K = smear(cl, m); Rb = min(3 + 17 * K, .16 * np.sqrt(m.sum())); fw = 1.5 + .3 * (Rb - 3) * K; a = ss(-fw, fw, blur(sdf(m2).astype(np.float32), .7 + .22 * (Rb - 3) * K) - .3 * (fw - 1.5))
    a[(d < -np.maximum(lim, fw) - 1)] = 0; A = lab(cl); Wn = lambda q: np.clip(up(q, ww, hh), -8, 8)
    # zones inside: SAM probabilities, small feather, normalised
    fe = np.clip(.004 * ww, 1.2, 2.2); hard = lambda q: ss(-1.8 * fe, 1.8 * fe, sdf(solid(Wn(LG(q)) > 0, True)).astype(np.float32)); bo = hard(o["bowl"]); 
    # aperture = white ridge + the smooth part beside it that SAM calls neither bowl, crust nor rim, on the outer side of the canal
    yy, xx = np.mgrid[:288, :288]; f, bc = o["axis"], o["bc"]; da = (np.degrees(np.arctan2(yy - bc[1], xx - bc[0]) - np.arctan2(f[1], f[0])) + 180) % 360 - 180; rr = np.hypot(yy - bc[1], xx - bc[0]) / np.hypot(*f); k5 = np.ones((5, 5), np.uint8)
    q = (np.minimum(o["shell"], o["shell2"]) > 0) & ~(cv2.dilate((o["bowl"] > 0).astype(np.uint8), k5) > 0) & (o["rim"] <= 0) & (o["crust"] <= 0) & (da > -2) & (da < 60) & (rr > .3) & (rr < .97) if (o["crust"] > 0).any() else np.zeros((288, 288), bool)
    q = cv2.morphologyEx(((o["aper"] > 0) | q).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); q = cv2.morphologyEx(q, cv2.MORPH_CLOSE, k5) | (o["aper"] > 0); ap = blur(cv2.resize(q.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR), max(.45 * cell, 1.)); ap = ss(.25, .75, ap) * (1 - bo)
    # the brown lip at the bowl's edge belongs to the rim (its raw a is -5..-8, the bowl's -11..-15), else it turns into an orange line
    db0 = sdf(bo > .5); bR = np.sqrt((bo > .5).sum() / np.pi); lip = ss(-10.5, -7.5, blur(A[..., 1], 1.)) * ss(.16 * bR, .05 * bR, db0) * ss(12., 22., A[..., 0]); lip = np.maximum(lip, ss(.022 * bR + 1.5, .5, db0) * .6); bo = bo * (1 - lip)
    rm = sig(Wn(LG(o["rim"]))) if (o["rim"] > 0).any() else np.zeros_like(bo)
    rm = np.maximum(rm, 0); db = -db0; bw = .035 * np.sqrt((bo > .5).sum()); band = ss(1.9 * bw, .8 * bw, db) * (db > 0)      # the lip right around the bowl
    red = ss(-8., -4.5, blur(A[..., 1], 1.5)); rm = np.maximum(rm * ss(3.5 * bw, 2. * bw, db), .0) ; rm = np.maximum(np.maximum(rm, band * (.35 + .65 * red)), LGrim(o, Wn) * red) * (1 - bo) * (1 - ap); rm = np.where(db0 > 0, 1 - bo, rm); cr = np.clip(1 - bo - ap - rm, 0, 1)
    if K > .02:      # smeared picture: the bowl's border follows the picture's own brightness ramp instead of a cut
        Lz = blur(A[..., 0], 1 + 1.5 * K); d1 = blur(db0.astype(np.float32), .3 * Rb); nb = lambda q: blur(Lz * q, Rb) / np.maximum(blur(q, Rb), 1e-4); co, ou = (d1 > .8 * Rb).astype(np.float32), ((d1 < -.8 * Rb) & (sdf(a > .5) > 1)).astype(np.float32); LF, LB = nb(co), nb(ou); al = np.clip((Lz - LB) / np.maximum(LF - LB, 8.), 0, 1); al = np.maximum(al * ss(-1.1 * Rb, -.5 * Rb, d1), ss(.6 * Rb, 1.1 * Rb, d1)); al = blur(ss(.05, .95, al).astype(np.float32), .2 * Rb)
        k = ss(.05, .5, K); g = lambda q: blur(q.astype(np.float32), .01 + .35 * Rb * K); bo = (1 - k) * bo + k * al; ap = g(ap); rm = g(rm); t = np.maximum(ap + rm, 1e-4); f_ = np.minimum(1., (1 - bo) / t); ap, rm = ap * f_, rm * f_; cr = np.clip(1 - bo - ap - rm, 0, 1)
    s = bo + ap + rm + cr; R = {k: (v / s).astype(np.float32) for k, v in dict(bowl=bo, aper=ap, rim=rm, crust=cr).items()}
    # host rock
    y0 = int(o["y0"]); zr = np.full((CH, CW), -8., np.float32); zr[y0:y0 + CW] = np.clip(up(.5 * (np.clip(LG(o["rock"]), -8, 8) + np.clip(LG(o["rock2"]), -8, 8)), CW, CW, 1.2), -8, 8); S = np.zeros((CH, CW), np.float32); S[Y0:Y0 + hh, X0:X0 + ww] = a
    rk = solid((zr > 0) | (S > .5)); kr = int(.16 * np.sqrt(S.sum())) // 2 * 2 + 1; sc = 4; rs4 = cv2.resize(rk.astype(np.uint8), (CW // sc, CH // sc), interpolation=cv2.INTER_NEAREST); pd = kr // sc + 2; cz = cv2.morphologyEx(cv2.copyMakeBorder(rs4, pd, pd, pd, pd, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr // sc * 2 + 1,) * 2))[pd:-pd, pd:-pd]
    ad = (cv2.resize(cz, (CW, CH), interpolation=cv2.INTER_NEAREST) > 0) & ~rk & (cv2.dilate((cv2.resize(S, (CW // sc, CH // sc)) > .5).astype(np.uint8), np.ones((kr // sc * 2 + 1,) * 2, np.uint8)).repeat(sc, 0).repeat(sc, 1) > 0)
    if ad.any():     # a notch between shell and stone that is as bright as the stone is stone
        Y = blur(luma(x), 3.); yr, yb = np.median(Y[(zr > 1) & (S < .1)]), np.median(Y[~rk]); n, lb, st, _ = cv2.connectedComponentsWithStats(ad.astype(np.uint8))
        for q in range(1, n):
            if st[q, 4] > 60 and np.median(Y[lb == q]) > .4 * yb + .6 * yr: rk |= lb == q
        rk = solid(rk)
    G = np.sqrt(np.clip(luma(x), 0, 1)).astype(np.float32); dr = sdf(rk).astype(np.float32); gr = guided(blur(G, 1.), rk.astype(np.float32), 10, 4e-4); gr = np.where(dr > 9, 1., np.where(dr < -9, 0., gr)); rs = ss(-5., 5., blur(sdf(solid(gr > .5)).astype(np.float32), 2.))
    return dict(shell=S, rock=rs * (1 - S), win=(int(X0), int(Y0), int(ww), int(hh)), a=a, zone=R, sam=m, K=K, Rb=Rb)
def LGrim(o, Wn): return sig(Wn(LG(o["rim"]))) if (o["rim"] > 0).any() else 0.
from shell.look import lab
