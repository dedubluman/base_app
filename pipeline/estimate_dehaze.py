"""Per-frame veiling light A and dark-channel ratio map D (small res) for all frames, diver masked out,
smoothed over time. Saves work/dehaze.npz."""
import sys, time
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from pipeline.common import *
from pipeline import dehaze as DZ

src = DEN16 if len(list(DEN16.glob("*.png"))) >= N_FRAMES else SRC16
print("using", src, flush=True)
As, Ds = [], []
for i in range(N_FRAMES):
    rgb = DZ.to_small(load16(src / f"{i:04d}.png"))
    mp = WORK / "masks_A" / f"{i:05d}.png"
    dm = None
    if mp.exists():
        dm = cv2.resize(cv2.imread(str(mp), 0), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA) > 100
    A, D = DZ.estimate_one(rgb, dm)
    As.append(A); Ds.append(D)
As, Ds = np.stack(As), np.stack(Ds)
As_s, Ds_s = DZ.smooth_time(As, 3.0), DZ.smooth_time(Ds, 1.5)
np.savez(WORK / "dehaze.npz", A=As_s, D=Ds_s, A_raw=As, D_raw=Ds)
print("A raw std over time", As.std(0), "smoothed", As_s.std(0), "| D flicker (mean |dD|) raw %.4f smoothed %.4f" % (
    np.abs(np.diff(Ds, axis=0)).mean(), np.abs(np.diff(Ds_s, axis=0)).mean()))
