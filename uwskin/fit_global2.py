#!/usr/bin/env python3
"""Global grade fit v2: colour matrix + monotone curves + shared spatial gain field.

The reference grade darkens toward the bottom and the frame edges (a window /
vignette node), on top of a tone + colour transform. Model:

    pre  : y = curve( M x_lin_gain + b ),  x_gain = x * exp(S(pos))
    post : y = curve( M x + b ) * exp(S(pos))

S is a coarse GxG log-gain grid (bilinear), shared by all frames, smooth and
zero-mean. Leave-one-pair-out CV decides which variant generalises.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.fit_global import K, KNOTS, interp, load_pair, de

torch.set_num_threads(1)
G = 8


class Model2(torch.nn.Module):
    def __init__(self, mode="pre"):
        super().__init__()
        self.mode = mode
        self.dM = torch.nn.Parameter(torch.zeros(3, 3))
        self.b = torch.nn.Parameter(torch.zeros(3))
        step = float(KNOTS[1] - KNOTS[0])
        self.d = torch.nn.Parameter(torch.full((3, K - 1), float(np.log(np.expm1(step)))))
        self.y0 = torch.nn.Parameter(torch.full((3,), float(KNOTS[0])))
        self.S = torch.nn.Parameter(torch.zeros(G, G))

    def curves(self):
        inc = torch.nn.functional.softplus(self.d)
        return self.y0[:, None] + torch.cat([torch.zeros(3, 1), torch.cumsum(inc, 1)], 1)

    def field(self, pos):                         # pos (N,2) in 0..1 -> (N,) log gain
        S = self.S - self.S.mean()
        gx, gy = pos[:, 0] * (G - 1), pos[:, 1] * (G - 1)
        x0, y0 = gx.floor().clamp(0, G - 2).long(), gy.floor().clamp(0, G - 2).long()
        tx, ty = gx - x0, gy - y0
        return (S[y0, x0] * (1 - tx) * (1 - ty) + S[y0, x0 + 1] * tx * (1 - ty)
                + S[y0 + 1, x0] * (1 - tx) * ty + S[y0 + 1, x0 + 1] * tx * ty)

    def forward(self, x, pos):
        M = torch.eye(3) + self.dM
        gain = torch.exp(self.field(pos))[:, None]
        Y = self.curves()
        if self.mode == "pre":
            u = (x * gain) @ M.T + self.b
            return torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1)
        u = x @ M.T + self.b
        y = torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1)
        return y * gain


def fit(x, pos, y, mode, iters=450, lam_s=2e-3, lam_m=1e-3, lam_f=0.05):
    mdl = Model2(mode)
    opt = torch.optim.Adam(mdl.parameters(), lr=0.02)
    X, P, Yt = map(torch.from_numpy, (x, pos, y))
    opp = lambda c: torch.stack([c[:, 0] - c[:, 1], c[:, 2] - 0.5 * (c[:, 0] + c[:, 1])], 1)
    for it in range(iters):
        opt.zero_grad()
        p = mdl(X, P)
        loss = torch.nn.functional.smooth_l1_loss(p, Yt, beta=0.02) + \
            0.7 * torch.nn.functional.smooth_l1_loss(opp(p), opp(Yt), beta=0.02)
        Y = mdl.curves()
        S = mdl.S
        lap = ((S[1:-1, 1:-1] * 4 - S[:-2, 1:-1] - S[2:, 1:-1] - S[1:-1, :-2] - S[1:-1, 2:]) ** 2).mean()
        loss = loss + lam_s * ((Y[:, 2:] - 2 * Y[:, 1:-1] + Y[:, :-2]) ** 2).sum() / K \
            + lam_m * (mdl.dM ** 2).sum() + lam_f * lap
        loss.backward()
        opt.step()
    return mdl


def predict(mdl, img):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    pos = np.stack([xx / (W - 1), yy / (H - 1)], -1).reshape(-1, 2).astype(np.float32)
    with torch.no_grad():
        return mdl(torch.from_numpy(img.reshape(-1, 3).astype(np.float32)), torch.from_numpy(pos)).numpy().reshape(img.shape)


def save_model(mdl, path):
    S = (mdl.S - mdl.S.mean()).detach().numpy()
    json.dump({"mode": mdl.mode, "M": (torch.eye(3) + mdl.dM).detach().numpy().tolist(),
               "b": mdl.b.detach().numpy().tolist(), "knots": KNOTS.tolist(),
               "curves": mdl.curves().detach().numpy().tolist(), "S": S.tolist(), "G": G}, open(path, "w"))


def build_data(n=70000):
    meta = json.loads((WORK / "ref_match.json").read_text())
    P = WORK / "probe"
    specs = [
        (210, meta["0"]["graded"], [P / "f210_person_0.png", P / "f210_snorkel_0.png", P / "f210_flipper_0.png"]),
        (172, meta["1"]["graded"], [P / "f172_person_0.png", P / "f172_snorkel_0.png", P / "f172_flipper_0.png"]),
        (meta["2"]["graded_frame"], meta["2"]["graded"], [P / "f73_diver_0.png"]),
    ]
    rng = np.random.default_rng(0)
    data = []
    for frame, gname, ex in specs:
        d, g, valid, cc = load_pair(frame, gname, ex)
        H, W = d.shape[:2]
        ii = rng.choice(np.flatnonzero(valid.ravel()), size=n, replace=False)
        yy, xx = np.unravel_index(ii, (H, W))
        data.append({"frame": frame, "d": d, "g": g, "valid": valid,
                     "x": d.reshape(-1, 3)[ii].astype(np.float32), "y": g.reshape(-1, 3)[ii].astype(np.float32),
                     "pos": np.stack([xx / (W - 1), yy / (H - 1)], 1).astype(np.float32)})
    return data


def main():
    data = build_data()
    modes = sys.argv[1:] or ["pre", "post"]
    best = None
    for mode in modes:
        print(f"=== mode {mode}", flush=True)
        scores = []
        for k in range(3):
            tr = [t for j, t in enumerate(data) if j != k]
            mdl = fit(*(np.concatenate([t[key] for t in tr]) for key in ("x", "pos", "y")), mode)
            te = data[k]
            base = de(te["d"], te["g"], te["valid"])
            hold = de(predict(mdl, te["d"]), te["g"], te["valid"])
            scores.append(hold[0])
            print(f"  LOO frame {te['frame']}: dE00 median/p90 identity {base[0]:.2f}/{base[1]:.2f} -> model {hold[0]:.2f}/{hold[1]:.2f}", flush=True)
        print(f"  mean LOO median dE00 = {np.mean(scores):.2f}")
        if best is None or np.mean(scores) < best[0]:
            best = (np.mean(scores), mode)
    mode = best[1]
    print(f"best variant: {mode}")
    mdl = fit(*(np.concatenate([t[key] for t in data]) for key in ("x", "pos", "y")), mode, iters=700)
    for t in data:
        r = de(predict(mdl, t["d"]), t["g"], t["valid"])
        print(f"full fit frame {t['frame']}: dE00 median/p90 {r[0]:.2f}/{r[1]:.2f}")
    save_model(mdl, WORK / "global_grade2.json")
    print("S (log-gain grid, rows=top->bottom):")
    print(np.round((mdl.S - mdl.S.mean()).detach().numpy(), 2))


if __name__ == "__main__":
    main()
