#!/usr/bin/env python3
"""Global grade fit v3: smooth polynomial spatial field + hue-safety regulariser.

Fixes v2 (free GxG grid): the grid learned an almost 17x step between two rows,
which rendered as a hard horizontal band in every frame, and the per-channel
curves extrapolated cyan highlights toward green on frames unlike the three
references. Here

  * the spatial log-gain is a low-order polynomial in (x', y):  smooth by
    construction, ~7 parameters, no bands.
  * unlabeled samples from other frames of the clip add an inequality loss:
    where the input water is at least as blue as green, the output may not be
    greener than blue (relu(G_out - B_out - eps)).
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
from uwskin.fit_global import K, KNOTS, interp, de
from uwskin.fit_global2 import build_data

torch.set_num_threads(1)
NB = 7


def basis(pos):
    """pos (N,2) numpy/torch in 0..1 -> (N,NB) polynomial basis (no constant)."""
    x = 2 * pos[:, 0] - 1
    y = pos[:, 1]
    x2 = x * x
    return torch.stack([y, y * y, y ** 3, x2, x2 * y, x2 * x2, x2 * y * y], 1)


class Model3(torch.nn.Module):
    def __init__(self, mode="pre"):
        super().__init__()
        self.mode = mode
        self.dM = torch.nn.Parameter(torch.zeros(3, 3))
        self.b = torch.nn.Parameter(torch.zeros(3))
        step = float(KNOTS[1] - KNOTS[0])
        self.d = torch.nn.Parameter(torch.full((3, K - 1), float(np.log(np.expm1(step)))))
        self.y0 = torch.nn.Parameter(torch.full((3,), float(KNOTS[0])))
        self.c = torch.nn.Parameter(torch.zeros(NB))

    def curves(self):
        inc = torch.nn.functional.softplus(self.d)
        return self.y0[:, None] + torch.cat([torch.zeros(3, 1), torch.cumsum(inc, 1)], 1)

    def forward(self, x, pos):
        M = torch.eye(3) + self.dM
        gain = torch.exp(basis(pos) @ self.c)[:, None]
        Y = self.curves()
        if self.mode == "pre":
            u = (x * gain) @ M.T + self.b
            return torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1)
        u = x @ M.T + self.b
        return torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1) * gain


def fit(x, pos, y, xe, pe, mode, iters=450, lam_s=3e-3, lam_m=1e-3, lam_c=2e-3, lam_h=6.0):
    mdl = Model3(mode)
    opt = torch.optim.Adam(mdl.parameters(), lr=0.02)
    X, P, Yt, XE, PE = map(torch.from_numpy, (x, pos, y, xe, pe))
    opp = lambda c: torch.stack([c[:, 0] - c[:, 1], c[:, 2] - 0.5 * (c[:, 0] + c[:, 1])], 1)
    blue_in = (XE[:, 2] >= XE[:, 1] - 0.01).float()
    for it in range(iters):
        opt.zero_grad()
        p = mdl(X, P)
        loss = torch.nn.functional.smooth_l1_loss(p, Yt, beta=0.02) + \
            0.7 * torch.nn.functional.smooth_l1_loss(opp(p), opp(Yt), beta=0.02)
        Y = mdl.curves()
        pe_out = mdl(XE, PE)
        hue = (torch.relu(pe_out[:, 1] - pe_out[:, 2] - 0.01) * blue_in).mean()
        loss = loss + lam_s * ((Y[:, 2:] - 2 * Y[:, 1:-1] + Y[:, :-2]) ** 2).sum() / K \
            + lam_m * (mdl.dM ** 2).sum() + lam_c * (mdl.c ** 2).sum() + lam_h * hue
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
    json.dump({"mode": mdl.mode, "M": (torch.eye(3) + mdl.dM).detach().numpy().tolist(),
               "b": mdl.b.detach().numpy().tolist(), "knots": KNOTS.tolist(),
               "curves": mdl.curves().detach().numpy().tolist(), "c": mdl.c.detach().numpy().tolist()}, open(path, "w"))


def extra_samples(frames, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    xs, ps = [], []
    for f in frames:
        im = cv2.cvtColor(cv2.imread(str(frame_path(f))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        im = cv2.GaussianBlur(im, (0, 0), 1.5)
        H, W = im.shape[:2]
        ii = rng.choice(H * W, size=n, replace=False)
        yy, xx = np.unravel_index(ii, (H, W))
        xs.append(im.reshape(-1, 3)[ii]); ps.append(np.stack([xx / (W - 1), yy / (H - 1)], 1).astype(np.float32))
    return np.concatenate(xs), np.concatenate(ps)


def main():
    data = build_data()
    xe, pe = extra_samples([10, 30, 60, 100, 112, 126, 140, 154, 190, 250, 285])
    cat = lambda ts, k: np.concatenate([t[k] for t in ts])
    loo = "loo" in sys.argv
    if loo:
        scores = []
        for k in range(3):
            tr = [t for j, t in enumerate(data) if j != k]
            mdl = fit(cat(tr, "x"), cat(tr, "pos"), cat(tr, "y"), xe, pe, "pre")
            te = data[k]
            base, hold = de(te["d"], te["g"], te["valid"]), de(predict(mdl, te["d"]), te["g"], te["valid"])
            scores.append(hold[0])
            print(f"  LOO frame {te['frame']}: dE00 median/p90 identity {base[0]:.2f}/{base[1]:.2f} -> model {hold[0]:.2f}/{hold[1]:.2f}", flush=True)
        print(f"  mean LOO median dE00 = {np.mean(scores):.2f}")
    for mode in ("pre", "post"):
        mdl = fit(cat(data, "x"), cat(data, "pos"), cat(data, "y"), xe, pe, mode, iters=700)
        for t in data:
            r = de(predict(mdl, t["d"]), t["g"], t["valid"])
            print(f"[{mode}] full fit frame {t['frame']}: dE00 median/p90 {r[0]:.2f}/{r[1]:.2f}", flush=True)
        save_model(mdl, WORK / f"global_grade3_{mode}.json")
        print(f"[{mode}] c =", np.round(mdl.c.detach().numpy(), 2))


if __name__ == "__main__":
    main()
