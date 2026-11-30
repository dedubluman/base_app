#!/usr/bin/env python3
"""Global grade fit v4 = v3 + exposure normalisation.

The reference grade lifts the dark selfie shot while darkening the bright flat
shots, so a fixed brightness map compromises both. Each frame's input is
scaled before the curves by (m / m_ref)^-gamma, m = mean luma of the frame's
non-person pixels (the caller temporally smooths m); gamma, m_ref are fitted.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa
from uwskin.fit_global import K, KNOTS, interp, de
from uwskin.fit_global2 import build_data
from uwskin.fit_global3 import basis, NB

torch.set_num_threads(1)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
GCLAMP = (0.7, 1.5)


class Model4(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dM = torch.nn.Parameter(torch.zeros(3, 3)); self.b = torch.nn.Parameter(torch.zeros(3))
        step = float(KNOTS[1] - KNOTS[0])
        self.d = torch.nn.Parameter(torch.full((3, K - 1), float(np.log(np.expm1(step)))))
        self.y0 = torch.nn.Parameter(torch.full((3,), float(KNOTS[0])))
        self.c = torch.nn.Parameter(torch.zeros(NB))
        self.gamma = torch.nn.Parameter(torch.tensor(0.5)); self.lmref = torch.nn.Parameter(torch.tensor(float(np.log(0.42))))

    def curves(self):
        inc = torch.nn.functional.softplus(self.d)
        return self.y0[:, None] + torch.cat([torch.zeros(3, 1), torch.cumsum(inc, 1)], 1)

    def exposure(self, m):
        return torch.clamp(torch.exp(-self.gamma * (torch.log(m) - self.lmref)), *GCLAMP)

    def forward(self, x, pos, m):
        M = torch.eye(3) + self.dM
        gain = (torch.exp(basis(pos) @ self.c) * self.exposure(m))[:, None]
        u = (x * gain) @ M.T + self.b
        Y = self.curves()
        return torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1)


def fit(x, pos, m, y, xe, pe, me, iters=500, lam_s=3e-3, lam_m=1e-3, lam_c=2e-3, lam_h=6.0, lam_g=0.02):
    mdl = Model4(); opt = torch.optim.Adam(mdl.parameters(), lr=0.02)
    X, P, M_, Yt, XE, PE, ME = map(torch.from_numpy, (x, pos, m, y, xe, pe, me))
    opp = lambda c: torch.stack([c[:, 0] - c[:, 1], c[:, 2] - 0.5 * (c[:, 0] + c[:, 1])], 1)
    blue_in = (XE[:, 2] >= XE[:, 1] - 0.01).float()
    for it in range(iters):
        opt.zero_grad()
        p = mdl(X, P, M_)
        loss = torch.nn.functional.smooth_l1_loss(p, Yt, beta=0.02) + 0.7 * torch.nn.functional.smooth_l1_loss(opp(p), opp(Yt), beta=0.02)
        Y = mdl.curves(); pe_out = mdl(XE, PE, ME)
        hue = (torch.relu(pe_out[:, 1] - pe_out[:, 2] - 0.01) * blue_in).mean()
        loss = loss + lam_s * ((Y[:, 2:] - 2 * Y[:, 1:-1] + Y[:, :-2]) ** 2).sum() / K + lam_m * (mdl.dM ** 2).sum() \
            + lam_c * (mdl.c ** 2).sum() + lam_h * hue + lam_g * (mdl.gamma - 0.5) ** 2
        loss.backward(); opt.step()
    return mdl


def predict(mdl, img, m):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    pos = np.stack([xx / (W - 1), yy / (H - 1)], -1).reshape(-1, 2).astype(np.float32)
    with torch.no_grad():
        return mdl(torch.from_numpy(img.reshape(-1, 3).astype(np.float32)), torch.from_numpy(pos),
                   torch.full((H * W,), float(m))).numpy().reshape(img.shape)


def save_model(mdl, path):
    json.dump({"mode": "pre", "M": (torch.eye(3) + mdl.dM).detach().numpy().tolist(), "b": mdl.b.detach().numpy().tolist(),
               "knots": KNOTS.tolist(), "curves": mdl.curves().detach().numpy().tolist(), "c": mdl.c.detach().numpy().tolist(),
               "gamma": float(mdl.gamma), "mref": float(torch.exp(mdl.lmref)), "gclamp": list(GCLAMP)}, open(path, "w"))


def frame_mean(img, excl=None):
    l = img @ LUMA
    if excl is not None:
        l = l[excl]
    return float(l.mean())


def main():
    data = build_data()
    P = WORK / "probe"
    # per-frame exposure statistic m: mean luma of non-person pixels (probe masks for the 3 refs)
    exm = {210: [P / "f210_person_0.png"], 172: [P / "f172_person_0.png"], 79: [P / "f73_diver_0.png"]}
    for t in data:
        valid = np.ones(t["d"].shape[:2], bool)
        for mp in exm[t["frame"]]:
            m = cv2.imread(str(mp), 0); m = cv2.resize(m, valid.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
            valid &= ~(cv2.dilate(m.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0)
        t["m_val"] = frame_mean(t["d"], valid); t["m"] = np.full(len(t["x"]), t["m_val"], np.float32)
        print(f"frame {t['frame']}: non-person mean luma m = {t['m_val']:.3f}")
    rng = np.random.default_rng(1); xs, ps, ms = [], [], []
    for f in [10, 30, 60, 100, 112, 126, 140, 154, 190, 250, 285]:
        im = cv2.GaussianBlur(cv2.cvtColor(cv2.imread(str(frame_path(f))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255, (0, 0), 1.5)
        H, W = im.shape[:2]; ii = rng.choice(H * W, 20000, replace=False); yy, xx = np.unravel_index(ii, (H, W))
        xs.append(im.reshape(-1, 3)[ii]); ps.append(np.stack([xx / (W - 1), yy / (H - 1)], 1).astype(np.float32)); ms.append(np.full(20000, frame_mean(im), np.float32))
    xe, pe, me = np.concatenate(xs), np.concatenate(ps), np.concatenate(ms)
    cat = lambda k: np.concatenate([t[k] for t in data])
    mdl = fit(cat("x"), cat("pos"), cat("m"), cat("y"), xe, pe, me, iters=700)
    print(f"gamma = {float(mdl.gamma):.2f}  m_ref = {float(torch.exp(mdl.lmref)):.3f}")
    for t in data:
        r = de(predict(mdl, t["d"], t["m_val"]), t["g"], t["valid"])
        print(f"full fit frame {t['frame']}: dE00 median/p90 {r[0]:.2f}/{r[1]:.2f}  (exposure gain {float(mdl.exposure(torch.tensor(t['m_val']))):.2f})")
    save_model(mdl, WORK / "global_grade4.json")


if __name__ == "__main__":
    main()
