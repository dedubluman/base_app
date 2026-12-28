"""Far-segment skin (first half): per-frame a*/b* normalisation inside the skin key, luminance untouched.
For every frame the key-weighted mean (mu) of the graded a*,b* is measured (1060 px working size, same key / alpha as the
render) and a closed-loop residual (delta) is solved so that the corrected mean lands on the reference skin mean for that
haze level (linear between the two anchors' reference key means). mu / delta are smoothed over time (sigma 2 frames).
    python -m pipeline.skin_far"""
import sys, json
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from pipeline.common import *
from pipeline import grade as GR, params as PR, grade_fit as GF, dehaze as DZ
from pipeline.lut_fit import radius_map

RW, RH = GF.RW, GF.RH
FAR_FRAMES = (64, 88)           # phi = 1 up to f64, smoothstep to 0 at f88 ("roughly the first half")

P = PR.load_params(); DZ_ = PR.Dehaze(); DB = PR.dbar_all()
gp = json.loads((WORK / "grade_params.json").read_text())
rep = json.loads((WORK / "tune_look.json").read_text())
sec = gp["secondary"]["skin"]
d1, d2 = float(DB[ANCHORS[1]]), float(DB[ANCHORS[2]])
m1, m2 = rep["1"]["skin_mean_ref"], rep["2"]["skin_mean_ref"]            # [L, a, b] reference key means (near, far)
sec["far_target"] = dict(d=[d1, d2], ab=[m1[1:3], m2[1:3]])
gp["secondary"]["skin"] = sec; gp["far_frames"] = list(FAR_FRAMES)
(WORK / "grade_params.json").write_text(json.dumps(gp))
P["secondary"] = gp["secondary"]
print("far target (a*,b*): near anchor", np.round(m1[1:3], 2).tolist(), "at D", round(d1, 3), "| far anchor", np.round(m2[1:3], 2).tolist(), "at D", round(d2, 3))

T_of = lambda dbar: (1 - np.clip((dbar - d1) / (d2 - d1), 0, 1)) * np.array(m1[1:3]) + np.clip((dbar - d1) / (d2 - d1), 0, 1) * np.array(m2[1:3])
N = FAR_FRAMES[1] + 4
mu = np.zeros((N, 2)); dl = np.zeros((N, 2)); post0 = np.zeros((N, 2))
for i in range(N):
    small = cv2.resize(load16(DEN16 / f"{i:04d}.png"), (RW, RH), interpolation=cv2.INTER_AREA)
    A, D = DZ_.get(i)
    ad8 = cv2.resize(PR.diver_alpha_full(i), (RW, RH), interpolation=cv2.INTER_AREA)
    base = np.clip(GR.grade(small, A, D, dict(P, secondary=None), None), 0, 1)
    lab = GR.to_lab(base); w = GR.skin_weight(lab, ad8, RW); ws = w.sum()
    mu[i] = (lab[..., 1:3] * w[..., None]).reshape(-1, 2).sum(0) / ws
    T = T_of(float(DB[i])); delta = np.zeros(2)
    for it in range(3):
        out = GR.apply_skin(base, ad8, sec, RW, float(DB[i]), far=dict(mu=mu[i], delta=delta, phi=1.0))
        m = (GR.to_lab(out)[..., 1:3] * w[..., None]).reshape(-1, 2).sum(0) / ws
        if it == 0:
            post0[i] = m
        delta = delta + (T - m)
    dl[i] = delta
from scipy.ndimage import gaussian_filter1d
mu_s = gaussian_filter1d(mu, 2.0, axis=0, mode="nearest"); dl_s = gaussian_filter1d(dl, 2.0, axis=0, mode="nearest")
full = np.zeros((N_FRAMES, 4), np.float32)
full[:N, :2] = mu_s; full[:N, 2:] = dl_s
full[N:, :2] = mu_s[-1]; full[N:, 2:] = dl_s[-1]
np.save(WORK / "skin_far.npy", full)
print("saved work/skin_far.npy; mu range a %.1f..%.1f b %.1f..%.1f | delta range a %.1f..%.1f b %.1f..%.1f" % (mu_s[:, 0].min(), mu_s[:, 0].max(), mu_s[:, 1].min(), mu_s[:, 1].max(), dl_s[:, 0].min(), dl_s[:, 0].max(), dl_s[:, 1].min(), dl_s[:, 1].max()))
