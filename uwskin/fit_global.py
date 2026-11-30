#!/usr/bin/env python3
"""Fit the global (water + gear) grade from the ungraded/graded reference pairs.

Model: y_c = curve_c( (M x + b)_c )   x, y in display-referred RGB 0..1
       M = 3x3 matrix (starts at identity), b = bias,
       curve_c = monotone piecewise-linear curve with K knots per channel.

Fit pixels: frames decoded from the video (input), graded stills (target),
skin / person pixels excluded. Pixels near strong edges are dropped so a
sub-pixel misalignment or JPEG ringing cannot bias the colour fit.
Leave-one-pair-out cross-validation reports whether the model generalises.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.color import rgb2lab, deltaE_ciede2000

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uwskin.common import *  # noqa

torch.set_num_threads(1)
cv2.setNumThreads(1)
K = 33
KNOTS = np.linspace(-0.15, 1.15, K).astype(np.float32)


def hp(a, s=6):
    return a - cv2.GaussianBlur(a, (0, 0), s)


def load_pair(frame, graded_name, excl_masks, dilate=9):
    """Return decoded frame resized to the graded geometry (RGB 0..1), graded
    still (RGB 0..1) after ECC alignment, and a validity mask."""
    g = cv2.cvtColor(cv2.imread(str(UPLOADS / graded_name)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    d = cv2.cvtColor(cv2.imread(str(frame_path(frame))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    H, W = g.shape[:2]
    dr = cv2.resize(d, (W, H), interpolation=cv2.INTER_AREA)
    lg, ld = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY), cv2.cvtColor(dr, cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(hp(ld), hp(lg), warp, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        cc = -1.0
    if cc > 0.5:   # bring the decoded frame onto the graded geometry
        dr = cv2.warpAffine(dr, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    valid = np.ones((H, W), bool)
    for mp in excl_masks:
        m = cv2.imread(str(mp), 0)
        if m is None:
            continue
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        valid &= ~(cv2.dilate(m.astype(np.uint8), np.ones((2 * dilate + 1,) * 2, np.uint8)) > 0)
    # drop edges / noise: use smoothed images and low-gradient pixels only
    gs, ds = cv2.GaussianBlur(g, (0, 0), 1.5), cv2.GaussianBlur(dr, (0, 0), 1.5)
    for im in (cv2.cvtColor(gs, cv2.COLOR_RGB2GRAY), cv2.cvtColor(ds, cv2.COLOR_RGB2GRAY)):
        gx, gy = cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        valid &= mag < np.percentile(mag, 85)
    return ds, gs, valid, float(cc)


def interp(u, y):
    """Differentiable piecewise-linear lookup. u (N,), y (K,)."""
    kn = torch.from_numpy(KNOTS)
    idx = torch.clamp(torch.searchsorted(kn, u.detach().contiguous()) - 1, 0, K - 2)
    x0, x1 = kn[idx], kn[idx + 1]
    t = torch.clamp((u - x0) / (x1 - x0), 0, 1)
    return y[idx] * (1 - t) + y[idx + 1] * t


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dM = torch.nn.Parameter(torch.zeros(3, 3))
        self.b = torch.nn.Parameter(torch.zeros(3))
        # monotone curves: y_k = y_0 + cumsum(softplus(d)); init identity
        step = float(KNOTS[1] - KNOTS[0])
        d0 = float(np.log(np.expm1(step)))
        self.d = torch.nn.Parameter(torch.full((3, K - 1), d0))
        self.y0 = torch.nn.Parameter(torch.full((3,), float(KNOTS[0])))

    def curves(self):
        inc = torch.nn.functional.softplus(self.d)
        return self.y0[:, None] + torch.cat([torch.zeros(3, 1), torch.cumsum(inc, 1)], 1)

    def forward(self, x):                          # x (N,3)
        M = torch.eye(3) + self.dM
        u = x @ M.T + self.b
        Y = self.curves()
        return torch.stack([interp(u[:, c], Y[c]) for c in range(3)], 1)


def fit(x, y, iters=500, lam_s=2e-3, lam_m=1e-3, verbose=False):
    mdl = Model()
    opt = torch.optim.Adam(mdl.parameters(), lr=0.02)
    X, Yt = torch.from_numpy(x), torch.from_numpy(y)
    for it in range(iters):
        opt.zero_grad()
        p = mdl(X)
        # chroma-weighted loss: plain RGB + opponent channels (cast matters most)
        def opp(c):
            return torch.stack([c[:, 0] - c[:, 1], c[:, 2] - 0.5 * (c[:, 0] + c[:, 1])], 1)
        loss = torch.nn.functional.smooth_l1_loss(p, Yt, beta=0.02) + \
            0.7 * torch.nn.functional.smooth_l1_loss(opp(p), opp(Yt), beta=0.02)
        Y = mdl.curves()
        loss = loss + lam_s * ((Y[:, 2:] - 2 * Y[:, 1:-1] + Y[:, :-2]) ** 2).sum() / K + lam_m * (mdl.dM ** 2).sum()
        loss.backward()
        opt.step()
        if verbose and it % 100 == 0:
            print(f"   it {it} loss {loss.item():.5f}", flush=True)
    return mdl


def predict(mdl, img):
    with torch.no_grad():
        return mdl(torch.from_numpy(img.reshape(-1, 3).astype(np.float32))).numpy().reshape(img.shape)


def de(a, b, valid):
    la, lb = rgb2lab(np.clip(a, 0, 1)), rgb2lab(np.clip(b, 0, 1))
    d = deltaE_ciede2000(la, lb)[valid]
    return float(np.median(d)), float(np.percentile(d, 90))


def save_model(mdl, path):
    M = (torch.eye(3) + mdl.dM).detach().numpy().tolist()
    json.dump({"M": M, "b": mdl.b.detach().numpy().tolist(), "knots": KNOTS.tolist(),
               "curves": mdl.curves().detach().numpy().tolist()}, open(path, "w"))


def main():
    meta = json.loads((WORK / "ref_match.json").read_text())
    P = WORK / "probe"
    specs = [
        (210, meta["0"]["graded"], [P / "f210_person_0.png", P / "f210_snorkel_0.png", P / "f210_flipper_0.png"]),
        (172, meta["1"]["graded"], [P / "f172_person_0.png", P / "f172_snorkel_0.png", P / "f172_flipper_0.png"]),
        (meta["2"]["graded_frame"], meta["2"]["graded"], [P / "f73_diver_0.png"]),
    ]
    data = []
    rng = np.random.default_rng(0)
    for frame, gname, ex in specs:
        d, g, valid, cc = load_pair(frame, gname, ex)
        print(f"pair frame {frame}: ECC cc {cc:.3f}, fit pixels {int(valid.sum())}")
        ii = np.flatnonzero(valid.ravel())
        ii = rng.choice(ii, size=min(120000, len(ii)), replace=False)
        data.append({"frame": frame, "d": d, "g": g, "valid": valid,
                     "x": d.reshape(-1, 3)[ii].astype(np.float32), "y": g.reshape(-1, 3)[ii].astype(np.float32)})
    # leave-one-pair-out
    for k in range(3):
        tr = [t for j, t in enumerate(data) if j != k]
        mdl = fit(np.concatenate([t["x"] for t in tr]), np.concatenate([t["y"] for t in tr]))
        te = data[k]
        base = de(te["d"], te["g"], te["valid"])
        hold = de(predict(mdl, te["d"]), te["g"], te["valid"])
        ins = de(predict(mdl, tr[0]["d"]), tr[0]["g"], tr[0]["valid"])
        print(f"LOO hold-out frame {te['frame']}: dE00 median/p90  identity {base[0]:.2f}/{base[1]:.2f}  "
              f"model {hold[0]:.2f}/{hold[1]:.2f}   (in-sample frame {tr[0]['frame']}: {ins[0]:.2f}/{ins[1]:.2f})", flush=True)
    mdl = fit(np.concatenate([t["x"] for t in data]), np.concatenate([t["y"] for t in data]), iters=700)
    for t in data:
        r = de(predict(mdl, t["d"]), t["g"], t["valid"])
        print(f"full fit frame {t['frame']}: dE00 median/p90 {r[0]:.2f}/{r[1]:.2f}")
    save_model(mdl, WORK / "global_grade.json")
    print("saved", WORK / "global_grade.json")


if __name__ == "__main__":
    main()
