"""Fit primary parameters to class targets (Lab) + water tone distribution. python p3/fit.py"""
import sys, json, pickle; sys.path.insert(0, "/home/user/base_app")
import numpy as np
from scipy.optimize import minimize
from p3.primary import *; from p3.color import *
S = pickle.load(open("/home/user/base_app/p3/orig_samples.pkl", "rb")); V2 = pickle.load(open("/home/user/base_app/p3/v2_pairs.pkl", "rb"))
rng = np.random.default_rng(0); N = 5000
X = {k: (v[rng.choice(len(v), N, replace=False)] / 255.0).astype(np.float32) for k, v in S.items()}
# class targets (L,a,b) and weights (L, chroma).  Natural teal-integrated values; capital chroma left to the secondary.
T = {"water": ((51.0, -28, -6), 1.5, 3.0), "capital": ((78, -8, 14), 1.0, 0.25), "base": ((38, -27, 3), 0.7, 0.7),
     "shaft": ((26, -20, 9), 0.5, 0.5), "frag": ((34, -7, 9), 0.4, 0.4), "amph": ((18, -6, 8), 0.4, 0.4)}
PCT = [2, 5, 10, 25, 50, 75, 90, 95, 98]; WQ = np.percentile(V2["water"][1][:, 0], PCT)
QC = np.percentile(V2["capital"][0][:, 0], PCT) + 1.0   # capital: ~identity slope (HF energy), warm secondary adds the rest
free = [n for n in NAMES]
def vec2th(v): t = dict(DEFAULT); t.update({n: float(x) for n, x in zip(free, v)}); return t
def loss(v, report=False):
    th = vec2th(v); tot = 0.0; rep = {}
    for k, ((L, a, b), wl, wc) in T.items():
        lab = rgb2lab(primary(X[k], th)); m = np.median(lab, 0); e = np.array([(m[0] - L) * wl, (m[1] - a) * wc, (m[2] - b) * wc]); tot += (e ** 2).sum(); rep[k] = m.round(1).tolist()
    lw = rgb2lab(primary(X["water"], th))[:, 0]; q = np.percentile(lw, PCT); tot += 0.6 * ((q - WQ) ** 2).sum() / len(PCT) * 3; rep["water_q"] = q.round(1).tolist()
    mw = primary(X["water"], th).mean(0) * 255; tot += 0.8 * ((mw - np.array([27, 132, 126])) ** 2).sum(); rep["water_rgb_mean"] = mw.round(1).tolist()
    lc = rgb2lab(primary(X["capital"], th))[:, 0]; qc = np.percentile(lc, PCT); tot += 0.5 * ((qc - QC) ** 2).sum() / len(PCT) * 3; rep["cap_q"] = qc.round(1).tolist()
    return (tot, rep) if report else tot
v0 = np.array([DEFAULT[n] for n in free]); v0[free.index("gain_r")] = 1.2; v0[free.index("gain_g")] = .8; v0[free.index("gain_b")] = .6; v0[free.index("contrast")] = 2.0
bnds = [BOUNDS[n] for n in free]
best = None
for seed in range(3):
    st = v0 if seed == 0 else np.clip(v0 + np.random.default_rng(seed).normal(0, .08, len(v0)) * (np.array([b[1] - b[0] for b in bnds])), [b[0] for b in bnds], [b[1] for b in bnds])
    r = minimize(loss, st, method="Powell", bounds=bnds, options=dict(maxiter=60000, xtol=1e-4, ftol=1e-6))
    r = minimize(loss, r.x, method="Nelder-Mead", bounds=bnds, options=dict(maxiter=6000, xatol=1e-4, fatol=1e-6))
    print(seed, r.fun); best = r if best is None or r.fun < best.fun else best
th = vec2th(best.x); tot, rep = loss(best.x, True); print(json.dumps(th, indent=0)); print(rep); print("water target q", WQ.round(1).tolist())
json.dump(th, open("/home/user/base_app/p3/primary_params.json", "w"), indent=1)
