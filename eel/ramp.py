"""7. the 600 output frames: real graded pictures untouched, RIFE 4.26 (in square-root light) for the rest, then match_detail(). Alpha and eye masks travel on the
same RIFE flow, so the finish and the tests know the exact outline of synthetic frames too. python -m eel.ramp k n [--threads t] [--force]"""
import argparse, time
import torch, torch.nn.functional as F
from .base import *
from pipeline.ramp916 import match_detail
from pipeline.rife import RIFE
from pipeline.rife_warp import warp
rd = lambda p: cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


@torch.inference_mode()
def between(net, a, b, ma, mb_, f):
    """a, b: HxWx3 pictures, ma, mb_: HxWx2 (alpha, eyes) -> picture, masks at time f"""
    t = lambda z: torch.from_numpy(np.ascontiguousarray(z.transpose(2, 0, 1)))[None].float(); h, w = a.shape[:2]; pad = (0, -w % 128, 0, -h % 128); p = lambda z: F.pad(z, pad, mode="replicate"); A, B = p(t(np.sqrt(a))), p(t(np.sqrt(b)))
    fl, m, o = net.net(torch.cat((A, B), 1), float(f), [16, 8, 4, 2, 1]); m = torch.sigmoid(m); k = warp(p(t(ma)), fl[-1][:, :2]) * m + warp(p(t(mb_)), fl[-1][:, 2:4]) * (1 - m); g = lambda z: z[0, :, :h, :w].permute(1, 2, 0).clamp(0, 1).numpy(); return g(o[-1]) ** 2, g(k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--force", action="store_true"); a = ap.parse_args(); torch.set_num_threads(a.threads); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); fr = ramp()[1]
    todo = [j for j in [j for j, f in enumerate(fr) if f[0] == "rife"][a.k::a.n] if a.force or not (OUT / f"{j:04d}.png").exists()]; net = RIFE(); t0 = time.time(); gains = []
    ms = lambda n: np.stack([rd(GRD / f"{n:04d}_a.png").astype(np.float32) / 65535, rd(GRD / f"{n:04d}_e.png").astype(np.float32) / 255], -1)
    for c, j in enumerate(todo):
        _, p, q, f = fr[j]; A, B = load16(GRD / f"{p:04d}.png"), load16(GRD / f"{q:04d}.png"); o, m = between(net, A, B, ms(p), ms(q), f); o, g = match_detail(o.astype(np.float32), A, B, f); gains.append(g)
        cv2.imwrite(str(OUT / f"{j:04d}_a.png"), np.rint(m[..., 0] * 65535).astype(np.uint16)); cv2.imwrite(str(OUT / f"{j:04d}_e.png"), np.rint(m[..., 1] * 255).astype(np.uint8)); save16(OUT / f"tmp{a.k}.png", o); (OUT / f"tmp{a.k}.png").rename(OUT / f"{j:04d}.png")
        if c in (0, 2) or c % 20 == 0: print(f"[rife{a.k}] {c + 1}/{len(todo)} {(time.time() - t0) / (c + 1):.1f} s/frame, detail gains {g}", flush=True)
    print(f"[rife{a.k}] done, median gains", np.round(np.median(gains, 0), 2) if gains else "", flush=True)
