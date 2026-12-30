"""last pass over the whole sequence: among each frame's OWN SAM answers (present mask, the one of version 1, the pool) the chain with the least area changing hands between neighbours, held to the majority outline. No mask is copied from another frame. python -m shell.chain [write] -> sam_fix/IIII.npz"""
import sys
from shell.stable import *
from shell.choose import V1, cost
LAM = .6
def files(i): return [f for f in (WORK / f"sam_fix/{i:04d}.npz", V1 / f"{i:04d}.npz", WORK / f"sam/{i:04d}.npz") if f.exists()]
def regrid(z, i, a, b):
    """logits of window a on the grid of window b (same frame)"""
    if np.array_equal(a, b): return z
    A = grid2half(i, a); B = np.linalg.inv(np.r_[grid2half(i, b), [[0, 0, 1]]]); T = (np.r_[A, [[0, 0, 1]]] @ B)[:2]; return cv2.warpAffine(z.astype(np.float32), T, (288, 288), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-8.)
def answers(i, c):
    """list of (logits, window) of one frame"""
    r = []
    for f in files(i): o = np.load(f); r.append((logit(o, c), o["win"]))
    f = WORK / f"cand/{i:04d}.npz"
    if f.exists(): d = np.load(f); r += [(np.clip(LG(z), -8, 8), d["win"]) for z in d[c] if (z > 0).any()]
    return r
def job(a):
    k, c = a; cv2.setNumThreads(1); m = [patch_mask(z, k, w) > .5 for z, w in answers(U[k], c)]; keep, idx = [], []
    for q, v in enumerate(m):
        if v.sum() > 50 and not any(np.array_equal(v, w) for w in keep): keep.append(v); idx.append(q)
    return np.packbits(np.stack(keep).reshape(len(keep), -1), axis=1), idx
def costs(a): k, C, E = a; m = np.unpackbits(C, axis=1)[:, :P * P].reshape(-1, P, P); return np.array([cost(v.astype(np.float32), E) for v in m])
if __name__ == "__main__":
    res = {}
    for c in "SB":
        with Pool(4) as Q:
            CC = Q.map(job, [(k, c) for k in range(n)], chunksize=4); pick = np.zeros(n, int); full = lambda k: np.unpackbits(CC[k][0], axis=1)[:, :P * P].astype(np.float32); trans = []
            A = full(0); s = A.sum(1)
            for k in range(1, n): B = full(k); t = B.sum(1); trans.append((s[:, None] + t[None] - 2 * A @ B.T) / np.median(s)); A, s = B, t
            tot = lambda p: np.array([trans[k][p[k], p[k + 1]] for k in range(n - 1)]); print(c, "answers per frame", np.mean([len(v[1]) for v in CC]).round(1), "| area changing hands per step % now", 100 * tot(pick).mean().round(4), flush=True)
            for it in range(4):
                M = np.stack([np.unpackbits(CC[k][0][pick[k]])[:P * P].reshape(P, P) for k in range(n)]).astype(np.float32); E = expect(M); N0 = Q.map(costs, [(k, CC[k][0], E[k]) for k in range(n)], chunksize=8); D = LAM * N0[0]; back = []
                for k in range(1, n): V = D[:, None] + trans[k - 1]; b = V.argmin(0); back.append(b); D = V[b, np.arange(V.shape[1])] + LAM * N0[k]
                p = [int(D.argmin())]
                for b in back[::-1]: p.append(int(b[p[-1]]))
                p = np.array(p[::-1]); moved = int((p != pick).sum()); pick = p; print(c, "round", it, "changed", moved, "area changing hands %", (100 * tot(pick).mean()).round(3), "| node cost", np.mean([N0[k][pick[k]] for k in range(n)]).round(4), flush=True)
                if not moved: break
        res[c] = [CC[k][1][pick[k]] for k in range(n)]
    ch = [k for k in range(n) if res["S"][k] or res["B"][k]]; print("frames with another answer:", len(ch))
    if "write" in sys.argv:
        for k in ch:
            i = U[k]; o = read(i); L = {c: answers(i, c)[res[c][k]] for c in "SB"}; win = max((o["win"], L["S"][1], L["B"][1]), key=lambda w: int(w[2])); e8 = lambda z: np.clip(np.round(z * 8), -127, 127).astype(np.int8)
            if not np.array_equal(win, o["win"]):      # another window: rock, rim, crust... come from the answers given in that window
                src = [d for d in [dict(np.load(f)) for f in files(i) + [WORK / f"cand/{i:04d}.npz"] if f.exists()] if np.array_equal(d["win"], win) and "crust" in d]; assert src, i; o = {**o, **{q: v for q, v in src[0].items() if q not in ("S", "B", "tight")}}
            o["shell"] = o["shell2"] = e8(regrid(*[L["S"][0], i, L["S"][1], win])); o["bowl"] = e8(regrid(*[L["B"][0], i, L["B"][1], win])); np.savez_compressed(WORK / f"sam_fix/t{i}.npz", **o); (WORK / f"sam_fix/t{i}.npz").rename(WORK / f"sam_fix/{i:04d}.npz")
        print("written", len(ch))
