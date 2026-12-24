"""Practical-RIFE v4.26 (official weights, hzwer/RIFE on HuggingFace), CPU float32, arbitrary timestep."""
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from .rife_ifnet import IFNet

WEIGHTS = Path(__file__).resolve().parents[1] / "work/rife_dl/flownet_v4.26.pkl"


class RIFE:
    def __init__(self):
        self.net = IFNet()
        sd = torch.load(WEIGHTS, map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing = self.net.load_state_dict(sd, strict=False)
        self.net.eval().float()
        self.missing = missing

    @torch.inference_mode()
    def interp(self, f0, f1, t, scale=1.0):
        """f0, f1: float32 HxWx3 in [0,1] (RGB). Returns float32 HxWx3 at timestep t in (0,1)."""
        a = torch.from_numpy(np.ascontiguousarray(f0.transpose(2, 0, 1)))[None]
        b = torch.from_numpy(np.ascontiguousarray(f1.transpose(2, 0, 1)))[None]
        h, w = a.shape[2:]
        tmp = max(128, int(128 / scale))
        ph, pw = ((h - 1) // tmp + 1) * tmp, ((w - 1) // tmp + 1) * tmp
        pad = (0, pw - w, 0, ph - h)
        a, b = F.pad(a, pad, mode="replicate"), F.pad(b, pad, mode="replicate")
        scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        flow, mask, merged = self.net(torch.cat((a, b), 1), float(t), scale_list)
        out = merged[-1][:, :, :h, :w]
        return out[0].permute(1, 2, 0).clamp(0, 1).numpy()
