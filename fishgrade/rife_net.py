"""Practical-RIFE v4.26 (hzwer) IFNet, self-contained, CPU inference, arbitrary timestep.

Architecture transcribed from the official RIFEv4.26_0921 release (IFNet_HDv3.py);
`warp` is the standard backward warp (grid_sample). Weights: work/rife_dl/x/.../flownet.pkl,
loaded with weights_only=True.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / "work/rife_dl/x/RIFEv4.26_0921/flownet.pkl"
_grid: dict = {}


def warp(inp, flow):
    k = (str(flow.device), tuple(flow.shape))
    if k not in _grid:
        h = torch.linspace(-1.0, 1.0, flow.shape[3], device=flow.device).view(1, 1, 1, -1).expand(flow.shape[0], -1, flow.shape[2], -1)
        v = torch.linspace(-1.0, 1.0, flow.shape[2], device=flow.device).view(1, 1, -1, 1).expand(flow.shape[0], -1, -1, flow.shape[3])
        _grid[k] = torch.cat([h, v], 1)
    flow = torch.cat([flow[:, 0:1] / ((inp.shape[3] - 1.0) / 2.0), flow[:, 1:2] / ((inp.shape[2] - 1.0) / 2.0)], 1)
    g = (_grid[k] + flow).permute(0, 2, 3, 1)
    return F.grid_sample(inp, g, mode="bilinear", padding_mode="border", align_corners=True)


def conv(i, o, k=3, s=1, p=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, dilation=d, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * 1.0 / scale
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()

    def forward(self, x, timestep=0.5, scale_list=(16, 8, 4, 2, 1)):
        c = x.shape[1] // 2
        img0, img1 = x[:, :c], x[:, c:]
        timestep = (x[:, :1].clone() * 0 + 1) * timestep
        f0, f1 = self.encode(img0[:, :3]), self.encode(img1[:, :3])
        flow = mask = feat = None
        w0, w1 = img0, img1
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for i, b in enumerate(blocks):
            if flow is None:
                flow, mask, feat = b(torch.cat((img0[:, :3], img1[:, :3], f0, f1, timestep), 1), None, scale=scale_list[i])
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                fd, mask, feat = b(torch.cat((w0[:, :3], w1[:, :3], wf0, wf1, timestep, mask, feat), 1), flow, scale=scale_list[i])
                flow = flow + fd
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        return w0 * m + w1 * (1 - m), flow, m


class RIFE:
    def __init__(self):
        self.net = IFNet()
        sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        assert not missing, f"RIFE missing keys: {missing[:5]}"
        self.unexpected = unexpected
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, img0, img1, t: float, scale: float = 1.0):
        """img0/img1: float32 (1,3,H,W) in 0..1, H and W multiples of 64/scale-friendly (padded by caller)."""
        sl = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        out, flow, m = self.net(torch.cat((img0, img1), 1), t, sl)
        return out.clamp(0, 1)
