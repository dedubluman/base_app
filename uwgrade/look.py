"""Apply the fitted parametric look (3x3 mix -> per-channel monotone curves) in numpy."""
import json
import numpy as np

class GlobalLook:
    def __init__(self, path):
        d = json.load(open(path))
        self.M = np.array(d["M"], np.float32); self.off = np.array(d["off"], np.float32)
        self.cur = np.array(d["curves"], np.float32); self.margin = d["margin"]; self.K = d["K"]
        self.xk = np.linspace(0, 1, self.K, dtype=np.float32)
    def __call__(self, rgb):  # rgb float32 [...,3] in 0..1
        z = rgb @ self.M.T + self.off
        z = np.clip((z + self.margin) / (1 + 2 * self.margin), 0, 1)
        return np.stack([np.interp(z[..., c], self.xk, self.cur[c]) for c in range(3)], -1).astype(np.float32)
