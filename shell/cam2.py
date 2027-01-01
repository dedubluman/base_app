"""camera of v2: v1 camera corrected by the locked shell pose (work/lock.npz). The shell follows a planned path in OUTPUT time: x = 540 (slowly centred), height = smoothest slide that keeps the crop inside the source and hides as little of the tip as possible while the path stays within DEV px of its own sigma-4 average; roll = slow roll only.
python -m shell.cam2 -> work/cam2.npz (M per source frame), work/plan2.json"""
import sys, json
from scipy.ndimage import gaussian_filter1d as G, median_filter as MF
from shell.base import *
from shell.timemap import build as tm
from shell import camera as K
DEV, ROLL_S, ROLL_MAX = float(os.environ.get("DEV", 1.1)), 11., 6.; WH = float(os.environ.get("WH", 10))
u = tm()[0]; N = 450
def on(J, v): return np.interp(np.arange(float(N)), J, v)
def gm(sg): return np.stack([G(np.eye(N)[i], sg, mode="nearest") for i in range(N)], 1)
def slide(lo, hi, tip0, free):
    """heights y(j): lo <= y <= hi; px of tip below the picture = max(0, y - tip0) cost where the source shows the tip (free = 0); |y - G4 y| <= DEV; calm, near mid-height at both ends"""
    import clarabel, scipy.sparse as sp; from scipy.interpolate import BSpline
    dt = 5.; m = int(np.ceil((N - 1) / dt)) + 3; t = (np.arange(m + 4) - 3) * dt; B = np.stack([BSpline(t, np.eye(m)[r], 3, extrapolate=True)(np.arange(float(N))) for r in range(m)], 1); Kd = (np.eye(N) - gm(4.)) @ B; D3 = np.diff(np.eye(m), 3, axis=0); D1 = np.diff(np.eye(m), axis=0)[[0, 1, 2, -3, -2, -1]]; Z = np.zeros
    # variables: spline coefficients (px), hidden tip h(j) >= 0
    P = Z((m + N, m + N)); P[:m, :m] = 2 * (.02 * D3.T @ D3 + 2e-5 * B.T @ B + .05 * D1.T @ D1); P[m:, m:] = 2 * np.diag(np.where(free > .5, 1e-6, 2e-3 * WH)); c = np.r_[-2 * 2e-5 * B.T @ np.full(N, .5 * OH), np.where(free > .5, 1e-4, .06 * WH)]; I = np.eye(N)
    A = np.vstack([np.c_[-B, Z((N, N))], np.c_[B, Z((N, N))], np.c_[B, -I], np.c_[Z((N, m)), -I], np.c_[Kd, Z((N, N))], np.c_[-Kd, Z((N, N))]]); b = np.r_[-lo, hi, tip0, Z(N), np.full(2 * N, DEV)]; st = clarabel.DefaultSettings(); st.verbose = False; r = clarabel.DefaultSolver(sp.csc_matrix(np.triu(P) + 1e-9 * np.eye(m + N)), c, sp.csc_matrix(A), b, [clarabel.NonnegativeConeT(6 * N)], st).solve(); assert str(r.status) in ("Solved", "AlmostSolved"), r.status; x = np.array(r.x); return B @ x[:m], x[m:]
def build(verbose=True):
    L = np.load(WORK / "lock.npz"); U = L["U"].astype(int); J, X, th = L["J"], L["X"], L["th"]; M1 = np.load(WORK / "cam.npz")["M"]; E = {int(k): v for k, v in json.loads((WORK / "edges.json").read_text()).items()}; E = [E[i] for i in U]; inv = [np.linalg.inv(np.r_[M1[i], [[0, 0, 1]]]) for i in U]; toout = lambda k, p: (inv[k] @ [p[0], p[1], 1])[:2]; rot = lambda a: np.array([[np.cos(np.radians(a)), -np.sin(np.radians(a))], [np.sin(np.radians(a)), np.cos(np.radians(a))]])
    s = np.array([np.hypot(*M1[i][:, 0]) for i in U]); A = np.array([(M1[i] @ [*X[k], 1]) for k, i in enumerate(U)]); r1 = np.degrees(np.array([np.arctan2(M1[i][1, 0], M1[i][0, 0]) for i in U]))      # anchor in the source, v1 roll
    from shell.lock import smooth
    phi = smooth(th[:, None], ROLL_S)[:, 0]; dr = np.clip(th - phi, -ROLL_MAX, ROLL_MAX)
    # slow centring: outline centre against the tracked anchor
    e = np.array([toout(k, E[k]["c"]) for k in range(len(U))]) - X; e = smooth(MF(e, (9, 1), mode="nearest"), 9.); Dx = 540. - e[:, 0]; tot = np.radians(r1 + dr)
    # y of the anchor in the output: crop bottom inside the source (both corners), top inside too
    half = 540 * np.abs(np.sin(tot)) + 3.; lo = OH - ((H - A[:, 1]) / s - half) / np.cos(tot); tip = np.array([v["tip"] for v in E], float); tipd = (tip - A[:, 1]) / s; free = (tip >= H - 6).astype(float); t0 = OH - 2 - np.minimum(tipd, (H - A[:, 1]) / s); lj, tj, fj = on(J, lo), on(J, t0), on(J, free); lj = np.maximum(lj, .05 * OH); oy = np.array([origin(i)[1] for i in U]); hj = on(J, ((A[:, 1] - oy) / s - half - 1) / np.cos(tot)); hj = np.maximum(hj, lj + .01); y, hid = slide(lj, hj, tj, fj); Dy = np.interp(J, np.arange(float(N)), y)
    # correction of the fast part, measured on the result (trim.py)
    T_ = np.load(WORK / "trim.npz")["t"] if (WORK / "trim.npz").exists() else np.zeros((450, 3)); T_ = np.stack([np.interp(J, np.arange(float(N)), T_[:, q]) for q in range(3)], 1); Px, Py = Dx, Dy; Dx = Dx + T_[:, 0]; Dy = Dy + T_[:, 1]; dr = dr + T_[:, 2]
    M = np.full((495, 2, 3), np.nan); bad = []
    for k, i in enumerate(U):
        R = rot(dr[k]); Q = np.c_[R, X[k] - R @ [Dx[k], Dy[k]]]; m = M1[i][:, :2]; M[i] = np.c_[m @ Q[:, :2], m @ Q[:, 2] + M1[i][:, 2]]; c = M[i] @ np.array([[0, 0, 1], [OW, 0, 1], [0, OH, 1], [OW, OH, 1]]).T
        if c[0].min() < 0 or c[0].max() > W or c[1].min() < 0 or c[1].max() > H: bad.append((int(i), "source", np.round([c[0].min(), W - c[0].max(), c[1].min(), H - c[1].max()], 1).tolist()))
        w = c - np.array(origin(i))[:, None]
        if w.min() < 0 or w[0].max() > CW or w[1].max() > CH: bad.append((int(i), "window", np.round([w[0].min(), CW - w[0].max(), w[1].min(), CH - w[1].max()], 1).tolist()))
    info = dict(J=J, y=y, hid=hid, free=fj, Dx=Dx, Dy=Dy, Px=Px, Py=Py, dr=dr, phi=phi, total=np.degrees(tot))
    y1 = on(J, X[:, 1]); h1 = np.maximum(y1 - tj, 0) * (fj < .5)
    if verbose:
        print("v1: slide off its sigma-4 average %.2f px, tip hidden max %.0f px, frames > 3 px %d, sum %.0f" % (np.abs((np.eye(N) - gm(4.)) @ smooth(X[:, 1:2], 4.)[:, 0][np.abs(J[:, None] - np.arange(N)).argmin(0)]).max(), h1.max(), (h1 > 3).sum(), h1.sum()), "| now sum %.0f" % (hid * (fj < .5)).sum())
        Kd = np.eye(N) - gm(4.); dx = Kd @ on(J, Dx); dp = Kd @ on(J, phi); vis = (fj < .5); print("planned path off its sigma-4 average: x %.2f y %.2f px, roll %.2f deg" % (np.abs(dx).max(), np.abs(Kd @ y).max(), np.abs(dp).max()), "| extra tip hidden where the source shows it: max %.0f px, frames > 3 px %d (%s)" % ((hid * vis).max(), int(((hid * vis) > 3).sum()), np.flatnonzero((hid * vis) > 3).tolist()[:1] + np.flatnonzero((hid * vis) > 3).tolist()[-1:]), "| height %", (y[::30] / 19.2).round(1).tolist()); print("roll correction p95/max", np.percentile(np.abs(dr), [95, 100]).round(2), "camera roll max", np.abs(np.degrees(tot)).max().round(2), "| outside:", bad[:8], len(bad))
    return M, info, bad
if __name__ == "__main__": M, I, bad = build(); np.savez(WORK / "cam2.npz", M=M); (WORK / "plan2.json").write_text(json.dumps({k: np.asarray(v).round(4).tolist() for k, v in I.items()}))
