#!/usr/bin/env python3
"""Fit stone / water residual looks: input = globally graded source, target = reference, per SAM region."""
import json, sys
import cv2, numpy as np, torch
sys.path.insert(0, '.')
from uwgrade.look import GlobalLook
from uwgrade.fit_look import Look, to_dict, K

S = sys.argv[1]; torch.set_num_threads(2)
G = GlobalLook('uwgrade/look_global.json')
frames = {"1": 0, "2": 206}
pix = {"stone": ([], []), "water": ([], [])}
for k, fi in frames.items():
    d = np.load(S + f"pair{k}.npz"); R, W, v, A = d["R"], d["W"], d["valid"], d["A"]
    al = cv2.imread(f".cache/alpha_dive_rock/{fi:05d}.png", 0)
    al = cv2.warpAffine(al, A, (R.shape[1], R.shape[0]))
    v = cv2.erode(v.astype(np.uint8), np.ones((15, 15))) > 0
    gs = G(W[..., ::-1] / 255.0)
    gs = cv2.GaussianBlur(gs, (0, 0), 3)[::4, ::4]; Rb = cv2.GaussianBlur(R[..., ::-1] / 255.0, (0, 0), 3)[::4, ::4].astype(np.float32)
    a4 = cv2.GaussianBlur(al, (0, 0), 3)[::4, ::4] / 255.0; v4 = v[::4, ::4]
    for name, sel in (("stone", (a4 > 0.9) & v4), ("water", (a4 < 0.1) & v4)):
        pix[name][0].append(gs[sel]); pix[name][1].append(Rb[sel])
for name in pix:
    s = np.concatenate(pix[name][0]); r = np.concatenate(pix[name][1])
    print(name, "pixels", len(s))
    torch.manual_seed(0); m = Look(); opt = torch.optim.Adam(m.parameters(), lr=0.02)
    st = torch.tensor(s); rt = torch.tensor(r)
    for it in range(2000):
        opt.zero_grad(); p = m(st)
        y = m.curve_y()
        loss = (p - rt).abs().mean() + 4e-3 * (m.M - torch.eye(3)).pow(2).sum() + 0.02 * (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]).abs().mean() * K
        loss.backward(); opt.step()
    with torch.no_grad(): res = (m(st) - rt).abs().mean(0).numpy()
    print(name, "L1 before", np.abs(s - r).mean(0).round(4), "after", res.round(4))
    json.dump(to_dict(m), open(f"uwgrade/look_{name}.json", "w"))
