"""Practical-RIFE v4.26 (official weights from hzwer/RIFE) on CPU, float32. Arbitrary-timestep interpolation.
IFNet architecture code is taken verbatim from the release zip (work/rife_dl/x/RIFEv4.26_0921/IFNet_HDv3.py);
only the tiny `warp` helper (model/warplayer.py upstream) is re-implemented here."""
import sys, types, os, torch, torch.nn.functional as F
torch.set_num_threads(os.cpu_count())
dev = torch.device('cpu')
_grid = {}
def warp(inp, flow):
    k = (flow.shape[2], flow.shape[3])
    if k not in _grid:
        h = torch.linspace(-1.0, 1.0, flow.shape[3]).view(1,1,1,flow.shape[3]).expand(flow.shape[0],-1,flow.shape[2],-1)
        v = torch.linspace(-1.0, 1.0, flow.shape[2]).view(1,1,flow.shape[2],1).expand(flow.shape[0],-1,-1,flow.shape[3])
        _grid[k] = torch.cat([h, v], 1)
    f = torch.cat([flow[:,0:1]/((inp.shape[3]-1.0)/2.0), flow[:,1:2]/((inp.shape[2]-1.0)/2.0)], 1)
    g = (_grid[k] + f).permute(0,2,3,1)
    return F.grid_sample(inp, g, mode='bilinear', padding_mode='border', align_corners=True)

_m = types.ModuleType('model'); _w = types.ModuleType('model.warplayer'); _w.warp = warp
sys.modules['model'] = _m; sys.modules['model.warplayer'] = _w; _m.warplayer = _w
sys.path.insert(0, '/home/user/base_app/work/rife_dl/x/RIFEv4.26_0921')
import IFNet_HDv3 as ifn

class RIFE:
    def __init__(self):
        self.net = ifn.IFNet().eval()
        sd = torch.load('/home/user/base_app/work/rife_dl/x/RIFEv4.26_0921/flownet.pkl', map_location='cpu', weights_only=True)
        sd = {k.replace('module.',''): v for k,v in sd.items()}
        miss = self.net.load_state_dict(sd, strict=False)
        self.missing = [k for k in miss.missing_keys if not k.startswith(('teacher','caltime'))]
    @torch.inference_mode()
    def __call__(self, a, b, t, scale=1.0):
        """a,b: float32 numpy HxWx3 in [0,1]; t in (0,1). Returns (merged HxWx3, warp_err)."""
        import numpy as np
        h, w = a.shape[:2]; tmp = max(128, int(128/scale)); ph = ((h-1)//tmp+1)*tmp; pw = ((w-1)//tmp+1)*tmp
        def prep(x): 
            x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).float(); return F.pad(x, (0,pw-w,0,ph-h), mode='replicate')
        x = torch.cat([prep(a), prep(b)], 1)
        sl = [16/scale, 8/scale, 4/scale, 2/scale, 1/scale]
        flows, mask, merged = self.net(x, t, sl)
        out = merged[4][0,:,:h,:w].permute(1,2,0).numpy()
        w0, w1 = merged[3] if isinstance(merged[3], tuple) else (merged[3], merged[3])
        d = (w0[:,:,:h,:w] - w1[:,:,:h,:w]).abs().mean(1, keepdim=True)
        loc = float(F.avg_pool2d(d, 33, stride=8, padding=16).max())     # worst local (33 px) flow disagreement
        return np.clip(out,0,1), (float(d.mean()), loc)
