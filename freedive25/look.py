"""Look of the five reference photos as data: one LUT for water, one for seabed, one for the diver per photo, blended along the timeline.
RGB float32 0..1 in and out, CIELAB inside, radii in px of the 1060 px wide photos (k = picture scale relative to that)."""
import numpy as np, cv2, torch, scipy.sparse as sp
G = 17
lab = lambda x: cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
box = lambda a, r: cv2.boxFilter(a, -1, (2*r+1,)*2, borderType=cv2.BORDER_REFLECT)
erode = lambda m, r: cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)) > 0
ENV, DIV = (5, 2.5, 14, 2.5), (4, 2., 8, 2.)

def blur(a, s):
    """Gaussian; wide ones on a reduced copy (same result, much faster)"""
    a = a.astype(np.float32); q = int(s//4); h, w = a.shape[:2]
    if q < 2: return cv2.GaussianBlur(a, (0, 0), s)
    return cv2.resize(cv2.GaussianBlur(cv2.resize(a, (max(w//q, 2), max(h//q, 2)), interpolation=cv2.INTER_AREA), (0, 0), s/q), (w, h), interpolation=cv2.INTER_LINEAR)

# ---- LUT fitting -------------------------------------------------------------------------------------------------------------------------
def corners(X):
    x = np.clip(X, 0, 1)*(G-1); i = np.minimum(x.astype(int), G-2); f = x-i; I, W = [], []
    for d in np.ndindex(2, 2, 2): I.append(((i+d)*(G*G, G, 1)).sum(1)); W.append(np.prod(np.where(d, f, 1-f), 1))
    return np.stack(I, 1), np.stack(W, 1)

def differences(c):
    N = np.arange(G**3).reshape(G, G, G); m = len(c); T = np.concatenate([np.stack([np.moveaxis(N, a, 0)[s:G-m+1+s].ravel() for s in range(m)], 1) for a in range(3)]); n = len(T)
    D = sp.csr_matrix((np.tile(np.array(c, float), n), (np.repeat(np.arange(n), m), T.ravel())), (n, G**3)); return D.T @ D
D1, D2 = differences((-1, 1)), differences((1, -2, 1)); GRID = np.stack(np.meshgrid(*[np.linspace(0, 1, G)]*3, indexing='ij'), -1).reshape(-1, 3).astype(np.float32)

def trend(X, Y):
    """monotone tone curve + linear chroma model, Lab -> Lab, as a LUT: what colours the photo does not contain fall back to"""
    q = np.quantile(X[:, 0], np.linspace(.01, .99, 13)); x = (q[1:]+q[:-1])/2; y = np.array([np.median(Y[(X[:, 0] >= a) & (X[:, 0] <= b), 0]) for a, b in zip(q[:-1], q[1:])])
    for j in range(1, len(x)): y[j] = np.clip(y[j], y[j-1]+.3*(x[j]-x[j-1]), y[j-1]+4*(x[j]-x[j-1]))
    x, y = np.r_[0, x, 100], np.r_[max(0, y[0]-x[0]), y, 100]
    f = lambda Z: (lambda l, a, b: np.stack([np.ones_like(l), l, a, b, l*a/50, l*b/50], 1))(np.clip(Z[:, 0], q[0], q[-1]), Z[:, 1], Z[:, 2])
    A = f(X); M = np.linalg.solve(A.T @ A + len(A)*np.diag([0, 0, 1., 1., 1., 1.]), A.T @ Y[:, 1:]); g = lab(GRID[None])[0]; lo, hi = np.percentile(X[:, 1:], [.5, 99.5], 0); g[:, 1:] = np.clip(g[:, 1:], lo-8, hi+8)
    return rgb(np.concatenate([np.interp(g[:, 0], x, y)[:, None], f(g) @ M], 1)[None])[0]

def fit(X, Y, prior, lam=3., lam1=.05, mu=.02):
    """|LUT(X)-Y|^2 + lam |curvature|^2 + lam1 |slope|^2 + mu |.|^2 of (LUT - prior)"""
    I, W = corners(X); n = len(X); A = sp.csr_matrix((W.ravel(), (np.repeat(np.arange(n), 8), I.ravel())), (n, G**3))
    N = (A.T @ A + lam*D2 + lam1*D1 + mu*sp.eye(G**3)).toarray(); return prior + np.linalg.solve(N, A.T @ (Y - A @ prior))

def apply(L, x):
    """trilinear, float32 (cv2.remap would quantise to 1/32 of a cell and band the water)"""
    v = torch.from_numpy(np.ascontiguousarray(L.reshape(G, G, G, 3).transpose(3, 0, 1, 2)[None], np.float32)); g = torch.from_numpy(np.ascontiguousarray(x[None, None, ..., ::-1]*2-1, np.float32))
    return torch.nn.functional.grid_sample(v, g, mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0].permute(1, 2, 0).numpy()

# ---- two scales: colour from an edge-preserving base, luminance detail added back with a measured gain -----------------------------------
def guided(g, p, r, e): mg, mp = box(g, r), box(p, r); a = (box(g*p, r)-mg*mp)/(box(g*g, r)-mg*mg+e*e); return box(a, r)*g + box(mp-a*mg, r)

def base(X, rl, el, rc, ec, k=1.):
    rl, rc = max(1, round(rl*k)), max(1, round(rc*k)); L = guided(X[..., 0], X[..., 0], rl, el); return np.stack([L] + [guided(L, guided(L, X[..., j], rc, ec), max(1, rc//2), 1.) for j in (1, 2)], -1)

def fill(X, keep, k=1.):
    """colours of the kept region continued over the rest, so nothing bleeds across the diver's edge: right at the border the nearest pixels decide, further away wider and wider means.
    It has to join without a step: skin gets darker towards its edge, and a fill with the mean of the arm would draw a line along it"""
    w = keep.astype(np.float32); S, N, c = np.zeros(X.shape, np.float32), np.zeros(w.shape, np.float32), 1.
    for s in (.4, 1, 3, 8, 20, 60, 150): S += c*blur(X*w[..., None], s*k).reshape(X.shape); N += c*blur(w, s*k); c *= .02
    return np.where(keep[..., None], X, S/np.maximum(N, 1e-30)[..., None]).astype(np.float32)

core = lambda d, t=.35: d*d*d/(d*d + t*t)                                   # detail below about t L* units is noise and is not amplified

def skin(l, a, shorts):
    """soft skin weight inside the diver, from graded Lab: bright enough to be no black gear, and not the shorts"""
    m = (a > .9) & (shorts < .1); t = np.percentile(l[..., 0][m], 85) if m.sum() > 300 else 60.; u = np.clip((l[..., 0]/t - .3)/.25, 0, 1); return u*u*(3-2*u)*np.clip(1-shorts*1.5, 0, 1)*a

LB = np.arange(2.5, 100, 5)
def gamut(Y, m):
    """a*, b* range of a photo by brightness (rows: LB; a low, a high, b low, b high): no colour may appear that the photo does not contain"""
    l = Y[m]; R = np.full((len(LB), 4), np.nan)
    for i, c in enumerate(LB): q = l[np.abs(l[:, 0]-c) < 5]; R[i] = np.r_[np.percentile(q[:, 1], [1, 99]), np.percentile(q[:, 2], [1, 99])] if len(q) > 150 else np.nan
    ok = np.flatnonzero(~np.isnan(R[:, 0])); R = np.stack([np.interp(LB, LB[ok], R[ok, j]) for j in range(4)], 1)
    for i in range(len(LB)-2, -1, -1): R[i, ::2] = np.minimum(R[i, ::2], R[i+1, ::2]*LB[i]/LB[i+1])     # dark water may be as saturated as the water one step brighter: where a photo is dark only on its rocks, the limit would turn it into a reddish grey stain
    return R

def hold(l, R, soft=2.):
    """soft limit of a*, b* to the range R"""
    o = l.copy(); up = lambda x, h: np.where(x > h, h+soft*np.tanh((x-h)/soft), x)
    for j in (1, 2): lo, hi = [np.interp(l[..., 0], LB, R[:, 2*j-2+q]) for q in (0, 1)]; o[..., j] = -up(-up(l[..., j], hi), -lo)
    return o

def register(raw, ref):
    """reference photo on its raw video frame (same view, other size, 1-2 px bright rim) -> raw at the photo's size, trimmed photo, 3x3 matrix photo px -> raw px, correlation"""
    h, w = ref.shape[:2]; sx, sy = raw.shape[1]/(w-.6), raw.shape[0]/(h-.6); M = np.array([[sx, 0, sx/2-.5], [0, sy, sy/2-.5], [0, 0, 1.]]); soft = cv2.GaussianBlur(raw, (0, 0), max(.42*np.sqrt(max(sx*sx-1, 0)), .3))
    warp = lambda T, z, f: np.clip(cv2.warpAffine(soft, T[:2], z, flags=f | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), 0, 1); eq = cv2.createCLAHE(3, (8, 8))
    g = [eq.apply((cv2.cvtColor(q.astype(np.float32), cv2.COLOR_RGB2GRAY)*255).astype(np.uint8)) for q in (ref, warp(M, (w, h), cv2.INTER_LINEAR))]
    cc, A = cv2.findTransformECC(g[0], g[1], np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (3, 200, 1e-7), None, 5); T = M @ np.vstack([A, [0, 0, 1]]) @ np.array([[1, 0, 4], [0, 1, 4], [0, 0, 1.]]); y = ref[4:-6, 4:-6]
    return warp(T, y.shape[1::-1], cv2.INTER_LANCZOS4), y, T, float(cc)

# ---- the look of one photo ---------------------------------------------------------------------------------------------------------------
def prep(x, y, diver):
    """x raw, y reference (registered, RGB 0..1), diver = bool mask -> what the fits need"""
    X, Y = lab(x), lab(y); env, body = erode(~diver, 5), erode(diver, 1); T = np.stack([guided(X[..., 0], Y[..., 0], 5, 2.5), blur(Y[..., 1], 2), blur(Y[..., 2], 2)], -1)
    return dict(X=X, Y=Y, T=T, env=env, diver=body, B=base(fill(X, env), *ENV), D=base(fill(X, body), *DIV))

def lut(A, T, m, prior=None, n=30000, **kw):
    i = np.random.default_rng(0).permutation(np.flatnonzero(m))[:n]; a, t = A.reshape(-1, 3)[i], T.reshape(-1, 3)[i]; return fit(rgb(a[None])[0], rgb(t[None])[0], trend(a, t) if prior is None else prior, **kw)

def common(P):
    """prior from the normally exposed photos (P1..P4). Never put P5 in: it was shot 20 L* darker and would bend the shadows of all others"""
    return tuple(lut(np.concatenate([p[s][p[m]] for p in P])[None], np.concatenate([p['T'][p[m]] for p in P])[None], np.ones((1, sum(p[m].sum() for p in P)), bool), n=60000) for s, m in (('B', 'env'), ('D', 'diver')))

def fit_look(p, bed, shorts, prior=(None, None)):
    w = blur(bed, 8); wa, se, body = p['env'] & (w < .3), p['env'] & (w > .7), p['diver']; Y = p['Y']; al = lut(p['B'], p['T'], p['env'], prior[0], 40000)
    def gain(m): e = lambda q: np.sqrt((blur(q-blur(q, 4), .8)[m]**2).mean()); return float(np.clip(e(Y[..., 0])/e(p['X'][..., 0]), 1, 3.2)) if m.sum() > 500 else 1.6
    return dict(water=lut(p['B'], p['T'], wa, al, mu=.05), bed=lut(p['B'], p['T'], se, al, mu=.05) if se.sum() > 4000 else al, diver=lut(p['D'], p['T'], body, prior[1], 15000, lam=.6),
                g=np.array([gain(wa), gain(se), gain(erode(body, 1))]), gamut=gamut(Y, p['env']), shorts=np.median(Y[erode(shorts, 2)], 0), skin=np.median(Y[skin(Y, body*1., blur(shorts, 1)) > .6], 0))

def solid(bed, diver, feather, close=.02, hole=.03):
    """seabed weight from SAM's "ocean floor" mask (0..1): closes the gaps it leaves in shadows between rocks, fills islands smaller than `hole` of the picture, feathers the border
    (sigma in px). Under the diver the weight is continued from what is around: the diver never counts as seabed, or a ring of seabed colour glows around the body in open water"""
    h, w = bed.shape; r = max(1, int(close*w)); E = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*q+1,)*2); m = ((bed > .5) | diver).astype(np.uint8)
    m = cv2.morphologyEx(cv2.copyMakeBorder(m, r, r, r, r, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, E(r))[r:-r, r:-r]; n, c, st, _ = cv2.connectedComponentsWithStats(1-m, connectivity=4)
    for i in range(1, n):
        x, y, ww, hh, A = st[i]
        if A < hole*h*w and (x > 0) + (y > 0) + (x+ww < w) + (y+hh < h) >= 3: m[c == i] = 1
    keep = cv2.dilate(diver.astype(np.uint8), E(max(2, int(.006*w)))) == 0; return np.clip(blur(fill(m.astype(np.float32)[..., None], keep, w/1060.)[..., 0], feather), 0, 1)

def grade(x, looks, W, a, bed, shorts, k=1., Wb=None, Wd=None):
    """x: denoised picture; W, Wb, Wd: {photo: weight} for the water, the seabed and the diver, each sums to 1; a, bed, shorts: soft masks 0..1 of this very picture
    -> graded RGB, float"""
    mix = lambda n, V: sum(v*looks[p][n] for p, v in V.items()); Wb = Wb or W; Wd = Wd or W; X = lab(x); g, gb, gd, w = mix('g', W), mix('g', Wb), mix('g', Wd), bed[..., None]
    E, H = fill(X, erode(a < .03, max(2, round(1.7*k))), k), fill(X, erode(a > .97, max(1, round(1.3*k))), k); B, D = base(E, *ENV, k), base(H, *DIV, k); rb = rgb(B)      # the blurred rim belongs to nobody: kept, it draws a bright line around the diver
    o = (1-w)*hold(lab(apply(mix('water', W), rb)), mix('gamut', W)) + w*hold(lab(apply(mix('bed', Wb), rb)), mix('gamut', Wb)); o[..., 0] += ((1-bed)*g[0]+bed*gb[1])*core(E[..., 0]-B[..., 0])
    d = lab(apply(mix('diver', Wd), rgb(D))); d[..., 0] += gd[2]*core(H[..., 0]-D[..., 0])
    for name, s, keep in (('skin', skin(d, a, shorts), .85), ('shorts', shorts, .7)):                  # both land on the photo: median chroma fixed, a share of the local variation stays
        m = (s > .6) & (a > .9)
        if m.sum() > 300:
            c = np.median(d[m], 0); top = max(q[name][0] for q in looks.values())+1.5; v = keep*(d[..., 1:] - c[1:])
            if name == 'shorts': v[..., 0] = np.where(v[..., 0] > 0, 2.5*np.tanh(v[..., 0]/2.5), v[..., 0])       # skin shining through the wet cloth would make the hems lilac
            d[..., 1:] += s[..., None]*(mix(name, Wd)[1:] + v - d[..., 1:])
            d[..., 0] *= 1 - s*max(0., c[0]-top)/c[0]                                                 # no brighter than the brightest photo: near the surface skin and shorts would burn out
    a = a[..., None]; return rgb((1-a)*o + a*d)

lin = lambda v: np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
enc = lambda v: np.where(v <= .0031308, v*12.92, 1.055*np.maximum(v, 1e-9)**(1/2.4)-.055).astype(np.float32)
level = lambda x: float(np.median(lin(x[::4, ::4]) @ np.array([.2126, .7152, .0722])))                 # linear exposure level of a full raw frame

def develop(x, looks, W, Wb, a, bed, shorts, k=1., now=1., dark=1., open_=1., Wd=None):
    """grade(), with the first 1.3 s handled: the camera is still opening its exposure there, so every look gets the picture at the exposure it was fitted at.
    now, dark, open_ = level() of this full raw frame, of frame 0 and of frame 60"""
    if 5 not in W and 5 not in Wb: return grade(x, looks, W, a, bed, shorts, k, Wb, Wd)
    f = lambda g, V, Vb: lab(grade(enc(np.clip(lin(x)*g, 0, 1)), looks, V, a, bed, shorts, k, Vb)); rest = lambda V: {p: v/(1-V.get(5, 0)) for p, v in V.items() if p != 5} or {4: 1.}
    m = (W.get(5, 0)*(1-bed) + Wb.get(5, 0)*bed)[..., None]; return rgb(m*f(dark/now, {5: 1.}, None) + (1-m)*f(open_/now, rest(W), rest(Wb)))
