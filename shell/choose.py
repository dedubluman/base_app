"""keeps, among each frame's OWN SAM answers (pool.py), the one that agrees best with the majority of its neighbours; repeated until nothing changes. python -m shell.choose [write] -> sam_fix/IIII.npz"""
import sys, json
from shell.stable import *
Z = ("shell", "shell2", "bowl")
V1 = SC / "v2/sam_fix_v1"
def old(i, win):
    """the answers of version 1 for this frame, if they were given in the same window"""
    for f in (V1 / f"{i:04d}.npz", WORK / f"sam/{i:04d}.npz"):
        if f.exists():
            o = np.load(f); return (np.stack([o["shell"], o["shell2"]]), o["bowl"][None]) if np.array_equal(o["win"], win) else None
def load_(i):
    """every answer of the pool, then those of version 1"""
    d = np.load(WORK / f"cand/{i:04d}.npz"); r = {c: d[c] for c in "SB"}; o = old(i, d["win"])
    if o: r = dict(S=np.concatenate([r["S"], o[0]]), B=np.concatenate([r["B"], o[1]]))
    return d, r
def cands(a):
    i, c = a; cv2.setNumThreads(1); k = U.index(i); d, r = load_(i); return np.stack([(patch_mask(np.clip(LG(z), -8, 8), k, d["win"]) * 255).astype(np.uint8) if (z > 0).any() else np.zeros((P, P), np.uint8) for z in r[c]])
YY, XX = np.mgrid[:P, :P].astype(np.float32)
def centre(m): s = max(float(m.sum()), 1.); return np.array([float((m * XX).sum()) / s, float((m * YY).sum()) / s])
def cost(m, E, soft=2.):
    """disputed area, whole chunks count double, and the shift of the centre in units of the shell's size"""
    e = E > .5; x = (m > .5) != e; ar = max(e.sum(), 1); w = np.minimum(np.abs(E - .5) * 2, 1); return 2.5 * float(np.hypot(*(centre(m) - centre(E)))) / np.sqrt(ar) + float((x * w).sum() / ar + soft * sum(q[2] for q in chunks(m, E)) / 100)
if __name__ == "__main__":
    L = [i for i in U if (WORK / f"cand/{i:04d}.npz").exists()]; new = {}
    with Pool(4) as Q: MM = {c: np.stack(Q.map(mask, [(k, c) for k in range(n)], chunksize=8)) for c in "SB"}; CC = {c: dict(zip(L, Q.map(cands, [(i, c) for i in L], chunksize=2))) for c in "SB"}
    for c in "SB":
        M = MM[c]; pick = {i: -1 for i in L}; first = {}
        for it in range(8):
            moved = 0
            for i in L if it % 2 == 0 else L[::-1]:
                k = U.index(i); E = expect(M, k=k); v = [cost(m.astype(np.float32) / 255, E) for m in CC[c][i]]; b = int(np.argmin(v)); now = cost(M[k], E); first.setdefault(i, now)
                if v[b] < now - 1e-4: M[k] = CC[c][i][b].astype(np.float32) / 255; pick[i] = b; moved += 1
            print(c, "round", it, "changed", moved, flush=True)
            if not moved: break
        last = {i: cost(M[U.index(i)], expect(M, k=U.index(i))) for i in L}; print(c, "cost before p50/p90/max", np.percentile(list(first.values()), [50, 90, 100]).round(3), "after", np.percentile(list(last.values()), [50, 90, 100]).round(3), "worst", sorted(((round(v, 2), i) for i, v in last.items()), reverse=True)[:12]); new[c] = pick; E = expect(M); s = np.array([sum(q[2] for q in chunks(M[k], E[k])) for k in range(n)]); lim = .8 if c == "S" else 1.6; print(c, "frames off by >=", lim, "%:", int((s >= lim).sum()), " ".join(f"{U[k]}:{s[k]:.1f}" for k in np.flatnonzero(s >= lim)))
    if "write" in sys.argv:
        m = 0
        for i in L:
            a, b = new["S"][i], new["B"][i]
            if a < 0 and b < 0: continue
            d, r = load_(i); o = read(i); same = np.array_equal(o["win"], d["win"])
            if not same:
                if a < 0 or b < 0: a, b = max(a, 0), max(b, 0)          # another window: both masks move to it
                o = {**o, **{q: d[q] for q in d.files if q not in ("S", "B", "tight")}}
            if a >= 0: o["shell"] = o["shell2"] = r["S"][a]
            if b >= 0: o["bowl"] = r["B"][b]
            np.savez_compressed(WORK / f"sam_fix/t{i}.npz", **o); (WORK / f"sam_fix/t{i}.npz").rename(WORK / f"sam_fix/{i:04d}.npz"); m += 1
        print("written", m)
