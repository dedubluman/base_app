import cv2, numpy as np
from pipeline import tested as T                                      # fit_sea, base, sea, lowpass, big, ridge, edge, guard: used unchanged
blur = lambda z, s: cv2.GaussianBlur(z.astype(np.float32), (0, 0), s)
def low(L, bad):                                                      # water low-pass with him left out; narrow gaps in and around him are filled from further out
    o = None
    for s in (48, 12, 3):
        w = (T.small(bad) < .01).astype(np.float32); n = blur(w, s); q = blur(T.small(L) * w[..., None], s) / np.maximum(n, 1e-6)[..., None]
        k = np.clip((n - .02) / .15, 0, 1)[..., None]; o = q if o is None else q * k + o * (1 - k)
    return o.astype(np.float32)
T.lowpass = lambda L, bad, s=3.: low(L, bad)                          # fit_sea() uses it too
def inner(z, m, s):                                                   # blur that only sees pixels inside the class mask
    w = m.astype(np.float32); n = np.maximum(blur(w, s), 1e-3); return blur(z * (w[..., None] if z.ndim == 3 else w), s) / (n[..., None] if z.ndim == 3 else n)
def feats(L, l, ab, M):                                               # L*, its low-pass inside the class, smoothed a* b*
    lo, hi = M["lo"], M["hi"]; L0 = np.clip(L, lo[0], hi[0]); l = np.clip(l, lo[0], hi[0]); a, b = np.moveaxis(np.clip(ab, lo[1:], hi[1:]), -1, 0)
    L, l, a, b = L0 / 30, l / 30, a / 10, b / 8; return np.stack([np.ones_like(L), L, l, a, b, L * L, l * l, L * l, a * a, b * b, l * a, l * b, a * b, l ** 3], -1)
def prep(src, m, k=1.): return src[..., 0], inner(src[..., 0], m, 9 * k), inner(src[..., 1:], m, 2 * k)
def fit_class(pairs):                                                 # [(src Lab, ref Lab, class mask)] at photo size
    X, Y = [], []
    for s, r, m in pairs:
        q = cv2.erode(m.astype(np.uint8), np.ones((5, 5))) > 0; L, l, ab = prep(s, m); X.append(np.concatenate([L[q][:, None], l[q][:, None], ab[q]], 1)); Y.append(r[q])
    X, Y = np.concatenate(X), np.concatenate(Y); c = X[:, [0, 2, 3]]; M = dict(lo=np.percentile(c, .5, 0), hi=np.percentile(c, 99.5, 0), ol=np.percentile(Y, .1, 0), oh=np.percentile(Y, 99.9, 0))
    n = np.arange(5., 96, 5); v = [np.percentile(Y[np.abs(X[:, 0] - j) < 4, 0], 97) if (np.abs(X[:, 0] - j) < 4).sum() > 60 else np.nan for j in n]; ok = ~np.isnan(v)
    M["cx"], M["cy"] = n[ok], np.maximum.accumulate(np.array(v)[ok])       # brightest answer the photo gives at each source L*: no blown specks
    M["C"] = T.ridge(feats(X[:, 0], X[:, 1], X[:, 2:], M), Y, 1e-3); return M
def klass(M, src, m, k=1.):
    L, l, ab = prep(src, m, k); o = feats(L, l, ab, M) @ M["C"]; o = np.clip(o, M["ol"], M["oh"])
    o[..., 0] = np.minimum(o[..., 0], np.interp(L, M["cx"], M["cy"])); return o.astype(np.float32)
HL, HR = [10, 22, 38, 58], np.array([[.18, .25, .34, .50], [.30, .35, .58, .80]])             # smallest -a*/|b*| of the water in photo A and B by L*
def water(MA, MB, w, src, la, lb, ls, k=1.):                          # src Lab; la, lb = base() of A and B, ls = lowpass(), all sampled at the pixels of src
    o = (1 - w) * T.sea(MA, src, la, ls, k) + w * T.sea(MB, src, lb, ls, k)
    r = np.interp(o[..., 0], HL, (1 - w) * HR[0] + w * HR[1]); o[..., 1] = np.minimum(o[..., 1], -r * np.abs(o[..., 2])); return o.astype(np.float32)        # never violet
def weight(t): u = float(np.clip((t - 1.4) / (16.07 - 1.4), 0, 1)); return u * u * (3 - 2 * u)      # 0 = photo A, 1 = photo B
def diver(D, w, src, maps, k=1.):                                      # D[(photo, class)] = fit_class(...); maps = {class: soft 0-1 map}, together 1 on him
    o = 0; n = sum(maps.values()) + 1e-6
    for c, m in maps.items():
        if m.max() > .01: o = o + (m / n)[..., None] * ((1 - w) * klass(D["A", c], src, m > .3, k) + w * klass(D["B", c], src, m > .3, k))
    return o.astype(np.float32)
