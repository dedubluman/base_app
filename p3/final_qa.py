"""python p3/final_qa.py GRADED.mp4  — transition ramps (from render qa json), matte-area trend, banding, 8 consecutive frames, per-class deltaE vs targets"""
import sys, json; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from p3.rd import *; from p3.m3 import classes, er, di, lab
G = sys.argv[1]; Q = json.load(open(G + ".qa.json")); out = {}
R = 25
for k in ("cap", "shaft", "dark"):
    s = np.zeros(2 * R + 1); n = np.zeros(2 * R + 1)
    for i, q in Q.items():
        if "prof_" + k in q: s += q["prof_" + k][0]; n += q["prof_" + k][1]
    p = s / np.maximum(n, 1); d = np.arange(-R, R + 1)
    inside = p[(d <= -10)].mean(); outside = p[(d >= 12)].mean()
    # width: distance between 90% and 10% of the (inside-outside) step, using monotone envelope of the mean profile
    t = (p - outside) / max(1e-6, inside - outside); dd = np.arange(-R, R + 1)
    def cross(level):
        for a in range(len(t) - 1):
            if (t[a] - level) * (t[a + 1] - level) <= 0 and t[a] != t[a + 1]: return dd[a] + (level - t[a]) / (t[a + 1] - t[a])
        return np.nan
    c10, c90 = cross(0.1), cross(0.9)
    out["transition_" + k] = dict(inside_dE=float(inside), outside_dE=float(outside), width_10_90_px=float(abs(c10 - c90)), profile=np.round(p, 2).tolist())
# matte area vs 5-frame trend (median of +-2)
for k in ("cap_area", "shaft_area", "dark_area"):
    a = np.array([Q[str(i)][k] for i in range(len(Q))]); tr = np.array([np.median(a[max(0, i - 2):i + 3]) for i in range(len(a))])
    dev = np.abs(a - tr) / np.maximum(tr, 1); ok = tr > 500
    out["area_" + k] = dict(frames_active=int(ok.sum()), max_dev_pct=float(100 * dev[ok].max()) if ok.any() else None, n_over_3pct=int((dev[ok] > .03).sum()) if ok.any() else 0)
# banding: isolated >=2-level steps inside flat water neighbourhoods (R,G channels)
def band(g, w):
    r = {}
    for c, nm in ((0, "R"), (1, "G")):
        v = g[..., c].astype(np.int16); dx = np.diff(v, axis=1); flat = (np.abs(dx) == 0).astype(np.float32)
        fl = cv2.boxFilter(flat, -1, (9, 1), normalize=True)
        step = (np.abs(dx) >= 2) & (fl > .8)
        r[nm] = float(step[w[:, :-1]].mean() * 100)
    return r
rows = []
for (i, o), (j, g) in zip(reader(SRC, step=30), reader(G, step=30)):
    yo = o.astype(np.float32) @ LUMA; M = classes(i, yo); w = er(M["water"], 5); rows.append((band(o, w), band(g, w)))
out["banding_pct_pixels_with_isolated_steps>=2"] = dict(orig=dict(R=float(np.mean([a["R"] for a, b in rows])), G=float(np.mean([a["G"] for a, b in rows]))), graded=dict(R=float(np.mean([b["R"] for a, b in rows])), G=float(np.mean([b["G"] for a, b in rows]))))
json.dump(out, open("/home/user/base_app/p3/final_qa.json", "w"), indent=1)
print(json.dumps({k: (v if not k.startswith("transition") else {a: b for a, b in v.items() if a != "profile"}) for k, v in out.items()}, indent=1))
