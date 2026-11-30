"""Reference-matched colour model.

A smooth, monotone, LUT-bakeable colour mapping (black offset -> 3x3 mix ->
per-channel monotone piecewise-linear curves -> small residual MLP) that is fitted
to (raw frame, reference image) pairs with a hierarchical prior: every look
(scene) gets its own parameters, softly tied to a shared set so that colours the
pair does not contain extrapolate to the film-wide behaviour instead of exploding.
"""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

K = 24  # curve knots


def srgb_to_lab(rgb):  # rgb in [0,1] (gamma encoded), (...,3)
    rgb = rgb.clamp(0, 1)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = rgb.new_tensor([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T
    xyz = xyz / rgb.new_tensor([0.95047, 1.0, 1.08883])
    eps = 216 / 24389
    f = torch.where(xyz > eps, (xyz + 1e-9) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], -1)


class Map(nn.Module):
    """One colour mapping. forward(x[N,3] in 0..1) -> [N,3] in 0..1."""

    def __init__(self, resid=True):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(3))
        self.M = nn.Parameter(torch.eye(3))
        self.delta = nn.Parameter(torch.full((3, K), float(np.log(np.expm1(1.0 / K)))))
        self.y0 = nn.Parameter(torch.zeros(3))
        self.resid = resid
        if resid:
            self.net = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 3))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def curve(self, z):  # z [N,3] -> [N,3]
        inc = F.softplus(self.delta)                       # [3,K]
        k = torch.arange(K, device=z.device, dtype=z.dtype)  # [K]
        t = (z.clamp(0, 1).unsqueeze(-1) * K - k).clamp(0, 1)   # [N,3,K]
        return self.y0 + (t * inc).sum(-1)

    def forward(self, x):
        z = (x - self.b) @ self.M.T
        y = self.curve(z)
        if self.resid:
            y = y + 0.15 * self.net(y)
        return y.clamp(0, 1)


def smooth_penalty(m: Map):
    inc = F.softplus(m.delta)
    d2 = inc[:, 1:] - inc[:, :-1]
    return (d2 ** 2).mean() * 50.0


def fit_hier(datasets: dict, steps=2500, lam_tie=0.02, lr=3e-3, resid=True, seed=0, log=print, lam_std=1.0):
    """datasets: {name: (x[N,3], y[N,3], w[N])} tensors in 0..1. Returns {name: Map}, shared Map."""
    torch.manual_seed(seed)
    shared = Map(resid)
    maps = {k: Map(resid) for k in datasets}
    for m in maps.values():
        m.load_state_dict(shared.state_dict())
    params = list(shared.parameters()) + [p for m in maps.values() for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        opt.zero_grad()
        loss = 0.0
        parts = []
        for k, (x, y, w) in datasets.items():
            idx = torch.randint(0, x.shape[0], (min(x.shape[0], 20000),))
            xb, yb, wb = x[idx], y[idx], w[idx]
            pred = maps[k](xb)
            lp, lt = srgb_to_lab(pred), srgb_to_lab(yb)
            de = (lp - lt).pow(2).sum(-1).add(1e-4).sqrt()
            l = (F.huber_loss(de, torch.zeros_like(de), delta=6.0, reduction="none") * wb).sum() / wb.sum()
            # least squares under mis-registration flattens contrast; keep L/a/b spread equal to the reference
            l = l + lam_std * ((lp.std(0) - lt.std(0)) ** 2).sum()
            loss = loss + l + smooth_penalty(maps[k])
            parts.append(float(l.detach()))
            tie = sum(((p - q) ** 2).sum() for p, q in zip(maps[k].parameters(), shared.parameters()))
            loss = loss + lam_tie * tie
        loss.backward()
        opt.step(); sched.step()
        if it % 500 == 0 or it == steps - 1:
            log(f"  it {it:4d} loss {float(loss):.3f} per-set huberΔE {[round(p,2) for p in parts]}")
    return maps, shared


@torch.no_grad()
def eval_de(m: Map, x, y):
    de = (srgb_to_lab(m(x)) - srgb_to_lab(y)).pow(2).sum(-1).sqrt()
    return float(de.mean()), float(de.median()), float(de.quantile(0.9))


@torch.no_grad()
def bake_lut(m: Map, n=33):
    g = torch.linspace(0, 1, n)
    r, gg, b = torch.meshgrid(g, g, g, indexing="ij")
    grid = torch.stack([r, gg, b], -1).reshape(-1, 3)
    out = torch.cat([m(c) for c in grid.split(20000)])
    return out.reshape(n, n, n, 3).numpy().astype(np.float32)   # [r,g,b,3]


def apply_lut(img_rgb, lut):
    """img_rgb: float32 [H,W,3] 0..1 (RGB). lut [n,n,n,3] indexed [r,g,b]. Trilinear."""
    n = lut.shape[0]
    t = torch.from_numpy(lut).permute(3, 2, 1, 0).unsqueeze(0)          # [1,3,b,g,r]
    g = torch.from_numpy(np.ascontiguousarray(img_rgb)).clamp(0, 1) * 2 - 1  # [H,W,3] (r,g,b) -> grid xyz = (r,g,b)
    grid = g.unsqueeze(0).unsqueeze(0)                                    # [1,1,H,W,3]
    out = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, :, 0].permute(1, 2, 0).numpy()
