"""Practical-RIFE v4.26 (official weights, hzwer/RIFE on HuggingFace, MIT licence), CPU float32, any time step.
Weights: https://huggingface.co/hzwer/RIFE/resolve/main/RIFEv4.26_0921.zip -> RIFEv4.26_0921/flownet.pkl -> work/flownet_v4.26.pkl"""
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn as nn
import torch.nn.functional as F
WEIGHTS = Path(__file__).resolve().parents[1]/"work"/"flownet_v4.26.pkl"

class RIFE:
    def __init__(self):
        self.net = IFNet(); sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True); miss = self.net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False); assert not miss.missing_keys, miss; self.net.eval().float()

    @torch.inference_mode()
    def between(self, f0, f1, t):
        """float32 RGB pictures in 0..1 -> the picture at time t between them"""
        a, b = [torch.from_numpy(np.ascontiguousarray(f.transpose(2, 0, 1)))[None] for f in (f0, f1)]; h, w = a.shape[2:]; pad = (0, -w % 128, 0, -h % 128); a, b = [F.pad(q, pad, mode="replicate") for q in (a, b)]
        return self.net(torch.cat((a, b), 1), float(t), [16, 8, 4, 2, 1])[2][-1][0, :, :h, :w].permute(1, 2, 0).clamp(0, 1).numpy()

def match_detail(o, a, b, f, bands=((0, 1.2), (1.2, 2.8)), r=22., cap=1.7):
    """an interpolated picture is a little softer than the real ones around it, which shows as pulsing: raise its fine luma detail locally to the mean of its two neighbours"""
    g = lambda q, s: cv2.GaussianBlur(q, (0, 0), s) if s else q; l = lambda q: (q @ np.array([.2126, .7152, .0722], np.float32)).astype(np.float32); y, ya, yb = l(o), l(a), l(b); d = np.zeros_like(y)
    for s0, s1 in bands:
        h = g(y, s0)-g(y, s1); e = lambda q: np.sqrt(np.maximum(g((g(q, s0)-g(q, s1))**2, r), 0)); t = (1-f)*e(ya)+f*e(yb); k = np.clip(t/np.maximum(e(y), 2e-4), 1, cap); k = 1+(k-1)*np.clip((t-6e-4)/1e-3, 0, 1); d += (g(k.astype(np.float32), 6.)-1)*h
    n = np.ones((3, 3), np.uint8); z = np.clip(y+d, cv2.erode(y, n)-.01, cv2.dilate(y, n)+.01); return np.clip(o+(z-y)[..., None], 0, 1).astype(np.float32)

# ---- network -----------------------------------------------------------------------------------------------------------------------------
_grid = {}


def warp(tenInput, tenFlow):
    k = (str(tenFlow.device), tuple(tenFlow.shape))
    if k not in _grid:
        dev = tenFlow.device
        hor = torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=dev).view(1, 1, 1, -1).expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
        ver = torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=dev).view(1, 1, -1, 1).expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
        _grid[k] = torch.cat([hor, ver], 1)
    f = torch.cat([tenFlow[:, 0:1] / ((tenInput.shape[3] - 1.0) / 2.0),
                   tenFlow[:, 1:2] / ((tenInput.shape[2] - 1.0) / 2.0)], 1)
    g = (_grid[k] + f).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(tenInput, g, mode="bilinear", padding_mode="border", align_corners=True)

def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),        
        nn.LeakyReLU(0.2, True)
    )

class Head(nn.Module):
    def __init__(self):
        super(Head, self).__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x, feat=False):
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if feat:
            return [x0, x1, x2, x3]
        return x3

class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super(ResConv, self).__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)

class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super(IFBlock, self).__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c//2, 3, 2, 1),
            conv(c//2, c, 3, 2, 1),
            )
        self.convblock = nn.Sequential(
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
        )
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4*13, 4, 2, 1),
            nn.PixelShuffle(2)
        )

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor= 1. / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor= 1. / scale, mode="bilinear", align_corners=False) * 1. / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        feat = tmp[:, 5:]
        return flow, mask, feat
        
class IFNet(nn.Module):
    def __init__(self):
        super(IFNet, self).__init__()
        self.block0 = IFBlock(7+8, c=192)
        self.block1 = IFBlock(8+4+8+8, c=128)
        self.block2 = IFBlock(8+4+8+8, c=96)
        self.block3 = IFBlock(8+4+8+8, c=64)
        self.block4 = IFBlock(8+4+8+8, c=32)
        self.encode = Head()

    def forward(self, x, timestep=0.5, scale_list=[8, 4, 2, 1], training=False, fastmode=True, ensemble=False):
        if training == False:
            channel = x.shape[1] // 2
            img0 = x[:, :channel]
            img1 = x[:, channel:]
        if not torch.is_tensor(timestep):
            timestep = (x[:, :1].clone() * 0 + 1) * timestep
        else:
            timestep = timestep.repeat(1, 1, img0.shape[2], img0.shape[3])
        f0 = self.encode(img0[:, :3])
        f1 = self.encode(img1[:, :3])
        flow_list = []
        merged = []
        mask_list = []
        warped_img0 = img0
        warped_img1 = img1
        flow = None
        mask = None
        loss_cons = 0
        block = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for i in range(5):
            if flow is None:
                flow, mask, feat = block[i](torch.cat((img0[:, :3], img1[:, :3], f0, f1, timestep), 1), None, scale=scale_list[i])
                if ensemble:
                    print("warning: ensemble is not supported since RIFEv4.21")
            else:
                wf0 = warp(f0, flow[:, :2])
                wf1 = warp(f1, flow[:, 2:4])
                fd, m0, feat = block[i](torch.cat((warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, timestep, mask, feat), 1), flow, scale=scale_list[i])
                if ensemble:
                    print("warning: ensemble is not supported since RIFEv4.21")
                else:
                    mask = m0
                flow = flow + fd
            mask_list.append(mask)
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[:, :2])
            warped_img1 = warp(img1, flow[:, 2:4])
            merged.append((warped_img0, warped_img1))
        mask = torch.sigmoid(mask)
        merged[4] = (warped_img0 * mask + warped_img1 * (1 - mask))
        return flow_list, mask_list[4], merged
