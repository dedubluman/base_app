"""Close-up SAM pass for small places (fingers, ankles, snorkel): one cell of SAM's 288 x 288 answer covers 3-4 source px on a crop of the whole body, but ~1.2 px on a 360 px square.
work/closeups.json: {frame: [{"id": items, "c": [X, Y], "side": 360, "clicks": [[sign, X, Y], ..], "text": 0/1}]} (source px).  Every frame is asked on its own pixels, with its own current mask as mask prompt.
Raw answers only -> work/samc/NNNN_k.npz (view f = flattened, s = plain stretch; m = mask prompt + clicks, p = clicks only; t* = text answers); closemerge.py decides.
   python -m pipeline.closeup --run k n --threads t [--views fs] [--frames ..] [--only M01,M03] [--force]"""
import argparse, json, time
import numpy as np, cv2
from .common import *
from . import plan as PL, flatclick as FC, sam_flat as FL
OUT = WORK / "samc"; TX = ["skin", "shorts", "shoe", "snorkel"]


def box(c, side, r):
    s = min(side, r[2] - r[0], r[3] - r[1]); x = int(np.clip(c[0] - s / 2, r[0], r[2] - s)); y = int(np.clip(c[1] - s / 2, r[1], r[3] - s)); return x, y, x + int(s), y + int(s)


def run(k, n, th, views, F, only, force, d):
    import torch; from . import sam_frames as SF
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); OUT.mkdir(exist_ok=True); C = json.loads((WORK / "closeups.json").read_text()); J = [(int(i), t, q) for i, L in C.items() for t, q in enumerate(L) if (not F or int(i) in F) and (not only or set(q["id"].split("+")) & only)]
    J.sort(key=lambda j: (j[2].get("prio", 9), j[0], j[1])); J = [j for j in J if force or not (OUT / f"{j[0]:04d}_{j[1]}.npz").exists() or any(f"{w}_m" not in np.load(OUT / f"{j[0]:04d}_{j[1]}.npz").files for w in views)][k::n]; print(f"[cl{k}] {len(J)} close-ups", flush=True); S = SF.Sam(); t0 = time.time()
    for c, (i, t, q) in enumerate(J):
        r = PL.roi(i); cb = box(q["c"], q["side"], r); w = cb[2] - cb[0]; u = np.s_[cb[1] - r[1]:cb[3] - r[1], cb[0] - r[0]:cb[2] - r[0]]; cur = FC.rd(d, i)[u]; p = cv2.resize(cur, (288, 288), interpolation=cv2.INTER_AREA); lg = np.log(np.clip(p, 1e-3, 1 - 1e-3) / np.clip(1 - p, 1e-3, 1)); f = OUT / f"{i:04d}_{t}.npz"; o = dict(np.load(f)) if f.exists() and not force else {}; o["cb"] = np.array(cb, np.int32)
        N = lambda a: (float((a[1] - cb[0]) / w), float((a[2] - cb[1]) / w)); P, Q = [N(a) for a in q["clicks"] if a[0] > 0][:4], [N(a) for a in q["clicks"] if a[0] < 0][:4]; core = SF.core_points(p, 4 - len(P)) if len(P) < 4 else []
        for v in views:
            if f"{v}_m" in o: continue
            S.image((FL.view(i) if v == "f" else SF.stretch(load16(WORK / "roi" / f"{i:04d}.png")))[u])
            if P + core:
                for nm, a in (("m", (lg, core + P, Q)), ("p", (None, core + P, Q))): z, iou, _ = S.refine(*a); o[f"{v}_{nm}"] = (SF.sig(z) * 255 + .5).astype(np.uint8); o[f"{v}_{nm}_iou"] = iou
            else: o[f"{v}_m"] = o[f"{v}_p"] = np.zeros((288, 288), np.uint8)
            if q.get("text"):
                if "close" not in S.text:
                    with torch.inference_mode(): S.text["close"] = S.m.backbone.forward_text(TX, device="cpu")
                pr, m = S._ground(S.text["close"], len(TX))
                for a, nm in enumerate(TX): g = torch.nonzero(pr[a] > .25).ravel().tolist(); o[f"{v}_t_{nm}"] = (torch.stack([m[a][b].sigmoid() for b in g]).amax(0).numpy() * 255 + .5).astype(np.uint8) if g else np.zeros((288, 288), np.uint8); o[f"{v}_s_{nm}"] = float(pr[a].max())
        np.savez_compressed(OUT / f"tmp{k}.npz", **o); (OUT / f"tmp{k}.npz").rename(f)
        if c < 2 or c % 15 == 0: e = (time.time() - t0) / (c + 1); print(f"[cl{k}] {c + 1}/{len(J)} f{i} {q['id']} {e:.0f}s each, ETA {e * (len(J) - c - 1) / 60:.0f} min", flush=True)
    print(f"[cl{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", nargs=2, type=int); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--views", default="f"); ap.add_argument("--frames"); ap.add_argument("--only"); ap.add_argument("--dir", default="sam_fix_prev"); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    run(*a.run, a.threads, a.views, {int(v) for v in a.frames.split(",")} if a.frames else None, set(a.only.split(",")) if a.only else None, a.force, a.dir)
