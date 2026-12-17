"""Load the fitted grade parameters (LUT, vignette, secondaries, strengths) and per-frame inputs."""
import json
import numpy as np, cv2
from .common import *
from .lut_fit import Vignette
MAT_MASKS = WORK / "masks_mat"      # MatAnyone 2 soft alpha, full resolution


def load_params():
    z = np.load(WORK / "lut.npz")
    gp = json.loads((WORK / "grade_params.json").read_text())
    return dict(omega=float(z["omega"]), lut=z["lut"], V=Vignette(z["V"]), secondary=gp["secondary"], split=gp.get("split"),
                clarity=gp["clarity"], contrast=gp["contrast"])


class Dehaze:
    def __init__(self):
        z = np.load(WORK / "dehaze.npz"); self.A, self.D = z["A"], z["D"]

    def get(self, i):
        return self.A[i], self.D[i]


def dbar_all():
    """per-frame haze level at the diver: alpha-weighted mean of the dehaze map D (time-smoothed), cached in work/dbar.npy"""
    p = WORK / "dbar.npy"
    if p.exists():
        return np.load(p)
    from .dehaze import smooth_time
    z = np.load(WORK / "dehaze.npz")["D"]
    v = np.zeros(len(z), np.float32)
    for i in range(len(z)):
        a = cv2.resize(diver_alpha_full(i), (z.shape[2], z.shape[1]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        v[i] = (z[i] * a).sum() / max(a.sum(), 1e-3)
    v = smooth_time(v[:, None], 1.5)[:, 0].astype(np.float32)
    np.save(p, v)
    return v


def diver_alpha_full(i):
    """full-resolution soft diver alpha (uint8) from the MatAnyone 2 stage"""
    return cv2.imread(str(MAT_MASKS / f"{i:05d}.png"), 0)


def far_args(i):
    """per-frame far-segment skin normalisation (see skin_far.py): dict(mu, delta, phi) or None. phi = 1 up to frame f0,
    smoothstep to 0 at f1, so the close-up frames keep the original fitted mapping."""
    p = WORK / "skin_far.npy"
    if not p.exists():
        return None
    gp = json.loads((WORK / "grade_params.json").read_text())
    f0, f1 = gp["far_frames"]
    x = np.clip((i - f0) / (f1 - f0), 0, 1)
    phi = 1.0 - x * x * (3 - 2 * x)
    if phi <= 0:
        return None
    v = np.load(p)[i]
    return dict(mu=v[:2].tolist(), delta=v[2:4].tolist(), phi=float(phi))
