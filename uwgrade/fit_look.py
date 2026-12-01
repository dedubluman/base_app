#!/usr/bin/env python3
"""Fit a parametric grade (3x3 mix -> per-channel monotone curves) from aligned
source/reference pairs. Optionally fits a second model on masked regions
(stone vs water) so the regional residual can be applied through SAM masks.
Output: look.json (matrix, curves) usable by grade.py."""
import json, sys
import cv2, numpy as np, torch

K = 24  # curve knots

def knots_init():
    return torch.linspace(0, 1, K)

class Look(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.M = torch.nn.Parameter(torch.eye(3))
        self.inc = torch.nn.Parameter(torch.zeros(3, K - 1))  # softplus increments
        self.off = torch.nn.Parameter(torch.zeros(3))
    def curve_y(self):
        d = torch.nn.functional.softplus(self.inc + 0.5413)  # ~1 at init
        y = torch.cat([torch.zeros(3, 1), torch.cumsum(d, 1)], 1)
        return y / y[:, -1:]
    def forward(self, x, margin=0.25):
        # x: N,3 in [0,1]; mix in a shifted/scaled domain so curves see [-margin, 1+margin]
        z = (x @ self.M.T + self.off)
        z = ((z + margin) / (1 + 2 * margin)).clamp(0, 1) * (K - 1)
        i = z.floor().clamp(0, K - 2).long(); f = z - i
        y = self.curve_y()
        out = torch.stack([y[c][i[:, c]] * (1 - f[:, c]) + y[c][i[:, c] + 1] * f[:, c] for c in range(3)], 1)
        return out

def fit(src, ref, iters=1500):
    torch.manual_seed(0)
    m = Look(); opt = torch.optim.Adam(m.parameters(), lr=0.02)
    s = torch.tensor(src, dtype=torch.float32); r = torch.tensor(ref, dtype=torch.float32)
    for it in range(iters):
        opt.zero_grad()
        pred = m(s)
        loss = (pred - r).abs().mean() + 1e-3 * (m.M - torch.eye(3)).pow(2).sum()
        # curve smoothness
        y = m.curve_y(); loss = loss + 0.02 * (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]).abs().mean() * K
        loss.backward(); opt.step()
    return m, float(loss)

def to_dict(m):
    return {"M": m.M.detach().tolist(), "off": m.off.detach().tolist(), "curves": m.curve_y().detach().tolist(),
            "margin": 0.25, "K": K}

if __name__ == "__main__":
    S = sys.argv[1]; out = sys.argv[2]
    src, ref = [], []
    for k in ("1", "2"):
        d = np.load(S + f"pair{k}.npz"); R, W, v = d["R"], d["W"], d["valid"]
        v = cv2.erode(v.astype(np.uint8), np.ones((15, 15))) > 0
        Rb = cv2.GaussianBlur(R, (0, 0), 3)[::4, ::4][v[::4, ::4]]
        Wb = cv2.GaussianBlur(W, (0, 0), 3)[::4, ::4][v[::4, ::4]]
        src.append(Wb[:, ::-1] / 255.0); ref.append(Rb[:, ::-1] / 255.0)
    src = np.concatenate(src); ref = np.concatenate(ref)
    print("pairs", src.shape)
    m, l = fit(src, ref)
    with torch.no_grad(): pred = m(torch.tensor(src, dtype=torch.float32)).numpy()
    print("L1 residual", np.abs(pred - ref).mean(0).round(4), "baseline", np.abs(src - ref).mean(0).round(4))
    print("M", np.round(m.M.detach().numpy(), 3).tolist())
    json.dump(to_dict(m), open(out, "w"))
