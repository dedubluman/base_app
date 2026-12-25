import sys, time, json
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
cv2.setNumThreads(1)
from pipeline.common import *
from pipeline import grade_fit as GF, dehaze as DZ
dz = np.load(WORK / "dehaze.npz")
params = {k: (dz["A"][ANCHORS[k]], dz["D"][ANCHORS[k]]) for k in (1, 2)}
best = None
for omega in (0.3, 0.5, 0.7, 0.85):
    t = time.time()
    data = GF.prepare(omega, params)
    lut, V = GF.fit_with_vignette(data, lam_s=3e-3, iters=3)
    ev = GF.evaluate(data, lut, V)
    m = float(np.mean(list(ev.values())))
    print("omega", omega, "in-sample dE2000", {k: round(v, 3) for k, v in ev.items()}, "mean %.3f" % m, "V(1)=%.2f" % V.vals[-1], "%.0fs" % (time.time() - t), flush=True)
    if best is None or m < best[0]:
        best = (m, omega, lut, V)
m, omega, lut, V = best
np.savez(WORK / "lut.npz", lut=lut, V=V.vals, omega=omega)
print("chosen omega", omega, "mean dE", round(m, 3))
