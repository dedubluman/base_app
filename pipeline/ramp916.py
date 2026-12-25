"""Output frames from the time map: real graded frames where they exist, RIFE for the missing timestamps, 180-degree motion blur from
2.5x upwards (one RIFE flow per real pair, sub-frames synthesised along it, averaged in linear light). -> work/out/NNNN.png + sharpen mask
   python -m pipeline.ramp916 k n [--threads t]"""
import argparse, json, time
import numpy as np, cv2, torch
import torch.nn.functional as TF
from .common import *
from .rife import RIFE
from .rife_warp import warp
CROP = WORK / "crop"; OUT = WORK / "out"


class Rife(RIFE):
    @torch.inference_mode()
    def flows(s, a, b, t=.5, scale=.5):
        A, B = [torch.from_numpy(np.ascontiguousarray(q.transpose(2, 0, 1)))[None] for q in (a, b)]; h, w = A.shape[2:]; tmp = int(128 / scale); pad = (0, (-w) % tmp, 0, (-h) % tmp); A, B = TF.pad(A, pad, mode="replicate"), TF.pad(B, pad, mode="replicate")
        fl, m, _ = s.net(torch.cat((A, B), 1), float(t), [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]); return A, B, fl[-1], torch.sigmoid(m), h, w

    @torch.inference_mode()
    def sub(s, F, ts):
        """sub-frames at times ts from the mid-frame flow (linear motion between the two real frames)"""
        A, B, fl, m, h, w = F
        for t in ts:
            if t <= .01 or t >= .99: q = A if t <= .01 else B
            else: w0 = m * (1 - t); w0 = w0 / (w0 + (1 - m) * t + 1e-6); q = warp(A, fl[:, :2] * (t / .5)) * w0 + warp(B, fl[:, 2:4] * ((1 - t) / .5)) * (1 - w0)
            yield q[0, :, :h, :w].permute(1, 2, 0).clamp(0, 1).numpy()


def main(k, n, th, skip=()):
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); T = json.loads((WORK / "timemap.json").read_text())["out"]; idx = np.array_split(np.arange(len(T)), n)[k]; net = None; C = {}; t0 = time.time(); done = 0
    def img(i):
        if i not in C: C[i] = load16(CROP / f"{i:04d}.png"); [C.pop(j) for j in [j for j in C if j < i - 6]]
        return C[i]
    sh = lambda i: cv2.imread(str(CROP / f"{i:04d}_sharp.png"), 0).astype(np.float32)
    for j in idx:
        p = OUT / f"{j:04d}.png"; S = T[j]["s"]
        if p.exists() or {i for q in S for i in q[:2]} & set(skip): continue
        if len(S) == 1 and S[0][2] == 0: o = img(S[0][0]); m = sh(S[0][0])
        else:
            net = net or Rife()
            if len(S) == 1: a, b, f = S[0]; o = net.interp(img(a), img(b), f); m = (1 - f) * sh(a) + f * sh(b)
            else:
                acc = 0; m = 0
                for a, b in sorted({(s[0], s[1]) for s in S}):
                    ts = [s[2] for s in S if (s[0], s[1]) == (a, b)]
                    for t, q in zip(ts, net.sub(net.flows(img(a), img(b)), ts)): acc = acc + np.power(q, 2.2)
                    m = m + len(ts) * .5 * (sh(a) + sh(b))
                o = np.power(acc / len(S), 1 / 2.2); m = .5 * m / len(S)
        save16(OUT / f"tmp{k}.png", o); cv2.imwrite(str(OUT / f"{j:04d}_sharp.png"), np.clip(m + .5, 0, 255).astype(np.uint8)); (OUT / f"tmp{k}.png").rename(p); done += 1
        if done % 20 == 1: print(f"[ramp{k}] {j - idx[0]}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    print(f"[ramp{k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--skip", help="json list of source frames that are not final yet"); a = ap.parse_args(); main(a.k, a.n, a.threads, json.load(open(a.skip)) if a.skip else ())
