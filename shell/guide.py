"""expected outlines (shell, bowl) for every used frame, only to decide WHERE TO CLICK: the outlines confirmed by the two references (A, B) are carried along with the picture; each frame's own SAM mask is followed as long as the outline moves little or nearly all neighbours agree; single chunks that appear or vanish are not followed.
python -m shell.guide -> work/guide_S.npy, guide_B.npy (uint8, half size, stabilised view of cam.npz), work/guide.json {frame: {S: [...], B: [...]}}"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell.masks import load, solid, LG, up
U = [int(i) for i in used()]; H2, W2 = OH // 2, OW // 2; n = len(U); CAM = np.load(WORK / "cam.npz")["M"]; LL = np.load(WORK / "stab_L.npy", mmap_mode="r") if (WORK / "stab_L.npy").exists() else None; SV = {}
def grid2half(i, win):
    """affine: half-size stabilised px -> SAM grid px (pixel-centre convention) of the close-up window"""
    M = CAM[i]; X0, Y0, ww, hh = [float(v) for v in win]; ox, oy = origin(i); s = np.array([288 / ww, 288 / hh]); A = M[:, :2] * 2 * s[:, None]; b = (M[:, :2] @ np.array([1., 1.]) + M[:, 2] - [ox + X0, oy + Y0]) * s - .5; return np.c_[A, b]
def to_half(z, i, win): return cv2.warpAffine(z.astype(np.float32), grid2half(i, win), (W2, H2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-8.)
def to_grid(m, i, win): return cv2.warpAffine(m.astype(np.float32), cv2.invertAffineTransform(grid2half(i, win)), (288, 288), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
def own(k):
    """this frame's SAM masks in the stabilised half-size view (0..255)"""
    cv2.setNumThreads(1); i = U[k]; o = load(i); f = lambda z: (np.clip(to_half(np.where(solid(z > 0), np.maximum(z, .01), np.minimum(z, -.01)), i, o["win"]) * 2 + .5, 0, 1) * 255).astype(np.uint8); return f(.5 * (np.clip(LG(o["shell"]), -8, 8) + np.clip(LG(o["shell2"]), -8, 8))), f(LG(o["bowl"]))
def Lm(k): return cv2.GaussianBlur(cv2.resize(np.array(LL[k]), (W2, H2), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
def G2(m, sg): return cv2.GaussianBlur(m, (0, 0), sg)
def flow(A, B, m, sg):
    f = cv2.DISOpticalFlow_create(1).calc(A, B, None); return G2(f * m[..., None], sg) / np.maximum(G2(m, sg), 1e-2)[..., None]
def vote(k, D=9):
    """share of the neighbours' masks (moved onto frame k with smoothed flow) that contain a pixel"""
    cv2.setNumThreads(1); S = SV["S"][k]; ys, xs = np.nonzero(S > 127); p = 60; w = np.s_[max(ys.min() - p, 0):min(ys.max() + p, H2), max(xs.min() - p, 0):min(xs.max() + p, W2)]; A = np.ascontiguousarray(Lm(k)[w]); h_, w_ = A.shape; gx, gy = np.meshgrid(np.arange(w_, dtype=np.float32), np.arange(h_, dtype=np.float32)); m = cv2.dilate((S[w] > 127).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32); V = {c: 0 for c in SV}; t = 0
    for d in range(-D, D + 1):
        q = k + d
        if not 0 <= q < n or abs(U[q] - U[k]) > D + 3: continue
        f = flow(A, np.ascontiguousarray(Lm(q)[w]), m, 14) if d else np.zeros((h_, w_, 2), np.float32); g = np.exp(-(d / 7.) ** 2); t += g
        for c in SV: V[c] = V[c] + g * cv2.remap(np.ascontiguousarray(SV[c][q][w]), gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR).astype(np.float32)
    o = {}
    for c in SV: z = np.zeros((H2, W2), np.uint8); z[w] = V[c] / t + .5; o[c] = z
    return o
def blobs(m, deep):
    """connected chunks deeper than `deep` px (largest distance to their border): mask, depth, area, centre"""
    m = m.astype(np.uint8); nn, lb, st, ce = cv2.connectedComponentsWithStats(m, connectivity=4)
    if nn < 2: return []
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3); r = []
    for q in np.flatnonzero(st[1:, 4] >= deep * deep) + 1:
        x, y, w, h = st[q, :4]; s = np.s_[y:y + h, x:x + w]; t = float(dt[s][lb[s] == q].max())
        if t > deep: r.append((lb == q, t, int(st[q, 4]), ce[q]))
    return r
def walk(a):
    k0, k1 = a; cv2.setNumThreads(1); d = 1 if k1 > k0 else -1; E = {c: SV[c][k0].astype(np.float32) for c in SV}; A = Lm(k0); out = {k0: {c: SV[c][k0].copy() for c in SV}}; gx, gy = np.meshgrid(np.arange(W2, dtype=np.float32), np.arange(H2, dtype=np.float32))
    for k in range(k0 + d, k1 + d, d):
        B = Lm(k); own_ = SV["S"][k]; ys, xs = np.nonzero((E["S"] > 127) | (own_ > 127)); p = 50; w = np.s_[max(ys.min() - p, 0):min(ys.max() + p, H2), max(xs.min() - p, 0):min(xs.max() + p, W2)]; m = cv2.dilate((own_[w] > 127).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32); f = flow(np.ascontiguousarray(B[w]), np.ascontiguousarray(A[w]), m, 12); f *= np.minimum(1, 12 / np.maximum(np.hypot(f[..., 0], f[..., 1]), 1e-3))[..., None]; h_, w_ = m.shape; ar = (E["S"] > 127).sum()
        for c in SV:
            P = np.zeros((H2, W2), np.float32); P[w] = cv2.remap(np.ascontiguousarray(E[c][w]), gx[:h_, :w_] + f[..., 0], gy[:h_, :w_] + f[..., 1], cv2.INTER_LINEAR); S = SV[c][k].astype(np.float32); V = VV[c][k]; N = S.copy()
            for b, t, a_, ce in blobs((P > 127) != (S > 127), max(3., .012 * np.sqrt(ar) + 1.5)):
                q = V[b].mean() / 255
                if (q > .8 if S[b].mean() > 127 else q < .2): continue          # nearly all neighbours say so too: the shape itself changed
                b = cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; N[b] = P[b]
            E[c] = N
        A = B; out[k] = {c: (E[c] + .5).astype(np.uint8) for c in SV}
    return out
def compare(k, S, E, c="S"):
    e = E > 127; s = S > 127; ar = (SV["S"][k] > 127).sum() if SV else e.sum(); lim = max(2., .008 * np.sqrt(4 * ar) + .6) if c == "S" else max(2., .010 * np.sqrt(4 * ar)); ys, xs = np.nonzero(e); q = np.array([xs.mean(), ys.mean()]) if len(ys) else np.zeros(2); return [(nm, round(t * 2, 1), a * 4, ((ce - q) * 2).round().astype(int).tolist()) for nm, m in (("miss", e & ~s), ("extra", s & ~e)) for _, t, a, ce in blobs(m, lim) if a > .004 * ar]
if __name__ == "__main__":
    with Pool(4) as P: r = P.map(own, range(n), chunksize=8)
    SV = dict(S=np.stack([a for a, _ in r]), B=np.stack([b for _, b in r]))
    with Pool(4) as P: r = P.map(vote, range(n), chunksize=6)
    VV = {c: np.stack([v[c] for v in r]) for c in SV}; ka, kb = U.index(AB["A"]), U.index(AB["B"])
    with Pool(4) as P: r = P.map(walk, [(ka, 0), (ka, kb), (kb, ka), (kb, n - 1)], chunksize=1)
    iou = lambda a, b: float(((a > 127) & (b > 127)).sum() / max(((a > 127) | (b > 127)).sum(), 1)); print({c: (round(iou(r[1][kb][c], SV[c][kb]), 3), round(iou(r[2][ka][c], SV[c][ka]), 3)) for c in SV}, "= A carried to B, B carried to A (IoU with the confirmed masks there)"); E = {}
    for c in SV: E[c] = np.stack([r[0][k][c] if k <= ka else ((1 - (k - ka) / (kb - ka)) * r[1][k][c] + (k - ka) / (kb - ka) * r[2][k][c]).astype(np.uint8) if k < kb else r[3][k][c] for k in range(n)]); np.save(WORK / f"guide_{c}.npy", E[c]); np.save(WORK / f"own_{c}.npy", SV[c])
    J = {}
    for k in range(n):
        v = {c: compare(k, SV[c][k], E[c][k], c) for c in SV}; v = {c: q for c, q in v.items() if q}
        if v: J[U[k]] = v
    (WORK / "guide.json").write_text(json.dumps(J)); pc = lambda k, v: 100 * sum(q[2] for q in v) / (4 * (E["S"][k] > 127).sum())
    for c in SV: t = {i: pc(U.index(i), v[c]) for i, v in J.items() if c in v}; print("outline" if c == "S" else "bowl", len(t), "frames off the guide;", sum(q >= 1.5 for q in t.values()), "by >= 1.5 % of the shell:", " ".join(f"{i}{J[i][c][0][0][0]}{q:.0f}" for i, q in t.items() if q >= 1.5))
