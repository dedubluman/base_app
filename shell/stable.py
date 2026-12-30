"""expected outline of every used frame in the frame of the locked shell pose (lock.npz): majority of the neighbouring frames' own masks (sigma 5 source frames, the frame itself left out), the two confirmed references count more. Only decides where to click and which of a frame's own SAM answers is kept.
python -m shell.stable [min %] -> work/stable_S.npy, stable_B.npy, work/stable.json {frame: {c: [chunk: sign, depth px, area %, centre in the patch]}}"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell.lock import U, J, n, P, C0, patch
from shell.guide import grid2half, blobs
from shell.masks import LG, solid
LK_ = np.load(WORK / "lock.npz"); POSE = np.c_[LK_["X"], LK_["th"], LK_["ls"]]; SZ = LK_["sz"]; IA = np.array(U, float)
def grid2patch(k, win):
    """affine: patch px -> SAM grid px of the window"""
    p = POSE[k]; a = np.radians(p[2]); s = SZ[k] * np.exp(p[3]) * .5; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s; t = np.array([(p[0] + .5) * .5 - .5, (p[1] + .5) * .5 - .5]) - R @ [C0, C0]; G_ = grid2half(U[k], win); return np.c_[G_[:, :2] @ R, G_[:, :2] @ t + G_[:, 2]]
def to_patch(z, k, win): return cv2.warpAffine(z.astype(np.float32), grid2patch(k, win), (P, P), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-8.)
def grid_of(E, k, win): return cv2.warpAffine(E.astype(np.float32), cv2.invertAffineTransform(grid2patch(k, win)), (288, 288), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
def read(i):
    for d in ("sam_fix", "sam"):
        f = WORK / f"{d}/{i:04d}.npz"
        if f.exists(): return dict(np.load(f))
def logit(o, c): return .5 * (np.clip(LG(o["shell"]), -8, 8) + np.clip(LG(o["shell2"]), -8, 8)) if c == "S" else np.clip(LG(o["bowl"]), -8, 8)
def patch_mask(z, k, win): return np.clip(to_patch(np.where(solid(z > 0), np.maximum(z, .01), np.minimum(z, -.01)), k, win) * 2 + .5, 0, 1).astype(np.float32)
def mask(a): k, c = a; cv2.setNumThreads(1); o = read(U[k]); return patch_mask(logit(o, c), k, o["win"])
def expect(M, sg=5., k=None):
    """weighted share of the neighbours that contain a pixel"""
    r = []
    for q in (range(n) if k is None else [k]):
        g = np.exp(-((IA - IA[q]) / sg) ** 2) * np.where(np.isin(U, list(AB.values())), 4., 1.) * (np.abs(IA - IA[q]) <= 2.4 * sg); g[q] = g[q] * .01 if U[q] not in AB.values() else 9; j = np.flatnonzero(g); r.append(((g[j] / g[j].sum()).astype(np.float32) @ M[j[0]:j[-1] + 1].reshape(-1, P * P)).reshape(P, P))
    return np.stack(r) if k is None else r[0]
def chunks(m, E, deep=1.8, share=.003):
    """chunks by which a mask leaves the expectation"""
    e = E > .5; m = m > .5; ar = max(e.sum(), 1); return [(sg, round(float(t), 1), round(100 * a / ar, 2), ce.round(1).tolist()) for sg, x in ((1, m & ~e), (-1, e & ~m)) for _, t, a, ce in blobs(x, deep) if a > share * ar]
if __name__ == "__main__":
    pm = float(sys.argv[1]) if len(sys.argv) > 1 else .8; D = {i: {} for i in U}
    with Pool(4) as Q: MM = {c: np.stack(Q.map(mask, [(k, c) for k in range(n)], chunksize=8)) for c in "SB"}
    for c in "SB":
        E = expect(MM[c]); np.save(WORK / f"stable_{c}.npy", (E * 255 + .5).astype(np.uint8))
        for k in range(n): D[U[k]][c] = chunks(MM[c][k], E[k])
        s = np.array([sum(q[2] for q in D[i][c]) for i in U]); lim = pm if c == "S" else 2 * pm; bad = [i for i, v in zip(U, s) if v >= lim]; print(c, "frames off:", int((s > 0).sum()), "| by >=", lim, "%:", len(bad), " ".join(f"{i}:{v:.1f}" for i, v in zip(U, s) if v >= lim))
    (WORK / "stable.json").write_text(json.dumps(D))
