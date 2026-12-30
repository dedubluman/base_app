"""corrects lock.npz with exhaustive pair measurements (lockcheck.pair_) between used frames 1..3 (fast part) or 1..2 (rest) apart: robust least squares over all poses, so that blurred frames cannot fool a local tracker. python -m shell.graph [rounds] -> work/lock.npz (old one kept as lock_before_graph.npz)"""
import sys, json, time
from multiprocessing import Pool
from shell import lockcheck as LC
from shell.lock import *
def meas(a):
    a, b = a; cv2.setNumThreads(1); A, oa = LC.img(a); w = patch(np.array(LC.GS[a]), LC.POSE[a], LC.SZ[a], .5).astype(np.float32) / 255; return LC.match(A, oa, w, b, LC.SZ[a])
if __name__ == "__main__":
    P_ = LC.POSE.copy(); fast = lambda k: J[k] < 90; only = "fast" in sys.argv; pairs = [(a, a + d) for a in range(n) for d in ((1, 2, 3, 4) if fast(a) else (1, 2)) if a + d < n and (fast(a) or not only)]; e = np.zeros((n, 3)); t0 = time.time()
    if "saved" in sys.argv: d_ = np.load(WORK / "graph_pairs.npz"); pairs, R = [tuple(v) for v in d_["pairs"].tolist()], d_["R"]
    else:
        with Pool(int(os.environ.get("PROCS", 4))) as Q: R = np.array(Q.map(meas, pairs, chunksize=6))
    a, b = np.array(pairs).T; th = np.radians(P_[a, 2]); m = np.c_[np.cos(th) * R[:, 0] - np.sin(th) * R[:, 1], np.sin(th) * R[:, 0] + np.cos(th) * R[:, 1], R[:, 2]]; q = np.clip((R[:, 3] - .55) / .35, .03, 1) ** 2; q = q * np.array([0, 1., .5, .15, .1])[b - a]; w = q.copy(); ok = (np.abs(R[:, 0] / LC.SZ[a]) < 19) & (np.abs(R[:, 1] / LC.SZ[a]) < 19) & (np.abs(R[:, 2]) < 4.3); w[~ok] = 0
    np.savez(WORK / "graph_pairs.npz", pairs=np.array(pairs), R=R)
    for it in range(30):
        L = np.zeros((n, n)); np.add.at(L, (a, a), w); np.add.at(L, (b, b), w); np.add.at(L, (a, b), -w); np.add.at(L, (b, a), -w); L += 1e-4 * np.eye(n); g = np.zeros((n, 3)); np.add.at(g, b, w[:, None] * m); np.add.at(g, a, -w[:, None] * m); e = np.linalg.solve(L, g); r = e[b] - e[a] - m; rr = np.hypot(np.hypot(r[:, 0], r[:, 1]) / .6, r[:, 2] / .25); w = q * ok / np.maximum(rr, .5)      # L1, not a redescending weight: that one may cut the chain at a blurred stretch
    print(f"{len(pairs)} pairs {time.time() - t0:.0f}s | measured shift p50/95/max", np.percentile(np.hypot(m[:, 0], m[:, 1]), [50, 95, 100]).round(2), "| neighbours only", np.percentile(np.hypot(m[:, 0], m[:, 1])[b - a == 1], [50, 95, 100]).round(2), "| left after the solve px", np.percentile(np.hypot(r[:, 0], r[:, 1]), [50, 90, 99]).round(2), "deg", np.percentile(np.abs(r[:, 2]), [50, 90, 99]).round(2)); hp = e - smooth(e, 4.); k = np.argsort(-np.hypot(hp[:, 0], hp[:, 1]))[:16]; print("largest fast corrections", sorted((int(J[v].round()), U[v], hp[v].round(1).tolist()) for v in k)); X = P_.copy(); z = max(b); e = e - e[z]; e[z + 1:] = 0; X[:, :3] += e; old = dict(np.load(WORK / "lock.npz")); np.savez(WORK / "lock_before_graph.npz", **old); old.update(X=X[:, :2], th=X[:, 2], ls=X[:, 3]); np.savez(WORK / "lock.npz", **old)
