"""PASS 4 refit (starts from the pass-3 solution; water targets raised ~12 % in chroma, no column set).  Fit the GLOBAL base transform (tone curve + tint tables + 3x3 matrix) to the reference region statistics (water thirds, skin, column, dark gear),
all regions going through the same function.  Writes work/grade3_params.json.   usage: fit3.py [frames]"""
import sys, os, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
os.environ["USE_PARTS"] = "1"
import grade4 as H
from scipy.optimize import least_squares
G = H.G; ss = H.ss; rng = np.random.default_rng(3)
FR = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [46, 100, 150, 192, 260, 363]
TG = {"water_top": [17.0, -7.4, -13.4], "water_mid": [9.6, -4.6, -13.2], "water_bottom": [5.0, -4.5, -10.8], "skin": [54.0, 8.0, 16.0], "columns": [17.5, 0.8, 7.0], "skin_mid": [36.0, 5.0, 8.0], "dark": [9.2, -0.7, -0.9]}
WT = {"water_top": 2.0, "water_mid": 2.0, "water_bottom": 2.0, "skin": 3.0, "columns": 0.0, "skin_mid": 0.0, "dark": 0.1}
S = {k: [] for k in TG}
for j in FR:
    x = G.s2l(G.frame_i(j)) * H.GWB; ad = H.masks4(j); ac = np.zeros_like(ad); PA = H.parts4(j); gv = H.gain_rows(j); Ld = np.load(G.CACHE / f"L_{j:04d}.npy").astype(np.float32)
    far = cv2.dilate(np.maximum(ad, ac), np.ones((25, 25), np.uint8)) < 0.02; v = np.arange(H.OH)[:, None] * np.ones((1, H.OW))
    sets = {"water_top": far & (v < H.OH / 3), "water_mid": far & (v >= H.OH / 3) & (v < 2 * H.OH / 3), "water_bottom": far & (v >= 2 * H.OH / 3),
            "skin": (PA[0] > 0.7) & (ad > 0.95) & (Ld > 58), "columns": ac > 0.9, "skin_mid": (PA[0] > 0.7) & (ad > 0.95) & (Ld > 30) & (Ld <= 58), "dark": ((PA[1] + PA[2] + PA[3] + PA[4]) > 0.9) & (ad > 0.95)}
    for k, m in sets.items():
        ys, xs = np.nonzero(m)
        if len(ys) < 50: continue
        sel = rng.choice(len(ys), min(4000, len(ys)), replace=False); S[k].append((x[ys[sel], xs[sel]], ys[sel], xs[sel], gv[ys[sel]]))
S = {k: tuple(np.concatenate([t[i] for t in v]) for i in range(4)) for k, v in S.items() if v}
print("[fit] samples", {k: len(v[1]) for k, v in S.items()}, flush=True)
NK = len(H.XK)
def pack(Pp): return np.concatenate([Pp["YK"], Pp["dA"], Pp["dB"], [Pp["kap"], Pp["kr"], Pp["kb"]], Pp["Moff"], Pp["amb_a"], Pp["amb_b"], Pp["cA"], Pp["cB"]])
def unpack(th):
    n = NK; return {"YK": th[:n].tolist(), "dA": th[n:n + 7].tolist(), "dB": th[n + 7:n + 14].tolist(), "kap": float(th[n + 14]), "kr": float(th[n + 15]), "kb": float(th[n + 16]), "Moff": th[n + 17:n + 23].tolist(), "amb_a": th[n + 23:n + 26].tolist(), "amb_b": th[n + 26:n + 29].tolist(), "cA": th[n + 29:n + 36].tolist(), "cB": th[n + 36:n + 43].tolist()}
def lab_means(Pp):
    Pq = dict(H.P); Pq.update(Pp); out = {}; H._FR = H.field_rows(Pq)
    for k, (xp, ys, xs, gvp) in S.items():
        lin = H.base_core(xp * gvp[:, None], H._FR[ys], H.Vg[ys, xs], H.VV[ys], Pq, H.Dg[ys, xs]); lab = H.lab_of(lin); out[k] = lab
    return out
th0 = pack(H.P)

def resid(th):
    Pp = unpack(th); labs = lab_means(Pp); r = []
    for k, lab in labs.items():
        m = lab.mean(0); t = np.array(TG[k]); w = WT[k]; r += [w * (m[0] - t[0]) / 3.0, w * 1.5 * (m[1] - t[1]) / 3.0, w * 1.5 * (m[2] - t[2]) / 3.0]
    yk = np.array(Pp["YK"]); sl = np.diff(yk) / np.diff(H.XK); r += list(30.0 * np.minimum(sl - 1.2, 0)) + list(30.0 * np.maximum(sl - 4.2, 0)) + list(0.6 * np.diff(sl))      # monotone, slope >= 1.2 (no plateau -> no posterised skin), smooth slope
    r +=  list(0.02 * np.diff(Pp["dA"], 2)) + list(0.02 * np.diff(Pp["dB"], 2))
    r += list(0.02 * (th - th0)[NK + 14:]) + list(0.002 * (th - th0)[NK:NK + 14])
    return np.array(r)
lo = np.full_like(th0, -np.inf); hi = np.full_like(th0, np.inf); lo[NK:NK+7] = [-12, -10, -9, -3, 2, 5, 0]; hi[NK:NK+7] = [-2, -2, -2, 8, 10, 8.5, 4]; lo[NK+7:NK+14] = [-16, -18, -18, -8, 4, 10, 2]; hi[NK+7:NK+14] = [-4, -8, -4, 2, 17, 15, 9]; lo[NK+14] = 0.05; hi[NK+14] = 0.9; lo[NK+15:NK+17] = 0.6; hi[NK+15:NK+17] = 1.8; lo[NK+17:NK+23] = -0.3; hi[NK+17:NK+23] = 0.3; lo[NK+23:NK+29] = -12; hi[NK+23:NK+29] = 12; lo[NK+29:NK+36] = [-12, -10, -9, -9, -8, -6, -4]; hi[NK+29:NK+36] = [-2, -2, -2, -2, 0, 2, 3]; lo[NK+36:NK+43] = [-16, -18, -18, -16, -14, -10, -6]; hi[NK+36:NK+43] = [-4, -8, -6, -6, -4, -2, 0]
th0 = np.clip(th0, lo + 1e-6, hi - 1e-6)
sol = least_squares(resid, th0, bounds=(lo, hi), max_nfev=300, x_scale="jac", diff_step=3e-3, verbose=2)
Pp = unpack(sol.x); labs = lab_means(Pp)
for k, lab in labs.items():
    m = lab.mean(0); print(f"[fit] {k:13s} Lab {np.round(m,1).tolist()} target {TG[k]}  L p5/50/95 {np.round(np.percentile(lab[:,0],[5,50,95]),1).tolist()}")
print("[fit] cool", np.round(Pp["cA"],1).tolist(), np.round(Pp["cB"],1).tolist()); print("[fit] amb", np.round(Pp["amb_a"],1).tolist(), np.round(Pp["amb_b"],1).tolist()); print("[fit] YK", np.round(Pp["YK"], 2).tolist(), "\n[fit] dA", np.round(Pp["dA"], 1).tolist(), "\n[fit] dB", np.round(Pp["dB"], 1).tolist(), "\n[fit] kap/kr/kb", round(Pp["kap"], 3), round(Pp["kr"], 3), round(Pp["kb"], 3), "Moff", np.round(Pp["Moff"], 2).tolist())
json.dump(Pp, open(H.W / "grade4_params.json", "w"))
