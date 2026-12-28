"""Re-prompt the pictures that failed the mask QA, up to 3 rounds; every candidate is a fresh SAM pass on that picture itself (never a copied mask).
Neighbours only tell WHERE to click: positive points where the flow-warped neighbours expect the diver and this picture lost him, negative points on
blobs nobody else sees. A candidate is kept only if it agrees better with the neighbours.  -> work/sam_fix/NNNN_parts.npz (masks.load merges it)
   python -m pipeline.sam_fix k n [--threads t] [--frames a,b]   after sam_qa"""
import argparse, json, time
import numpy as np, cv2, torch
from .common import *
from . import plan as PL, masks as MK, sam_frames as SF, sam_qa as QA
ROUNDS = (.30, .15, .50)                                       # crop margin of each round


def failed(mn=150, fast=400):
    """pictures with a solid blob (530x464 canvas px) that is lost or foreign; during the fast roll-over the flow itself is only good for big ones"""
    q = {int(i): v for i, v in json.loads((WORK / "sam_qa.json").read_text()).items()}; return sorted(i for i, v in q.items() if max([b[2] for n in ("on", "off") for b in v.get(n, [])], default=0) >= (fast if 16.35 < i / PL.FPS < 17.5 else mn))


def main(k, n, th, frames):
    torch.set_num_threads(th); cv2.setNumThreads(1); torch.set_flush_denormal(True); MK.FIX.mkdir(exist_ok=True); q = frames or failed(); U = [i for i in PL.used() if (WORK / "sam" / f"{i:04d}.npz").exists() and i / PL.FPS < PL.GONE]; todo = q[k::n]; S = SF.Sam() if todo else None; log = {}; t0 = time.time()
    print(f"[fix{k}] {len(todo)} pictures", flush=True)
    for c, i in enumerate(todo):
        if (MK.FIX / f"{i:04d}_parts.npz").exists() and not frames: continue
        N = sorted(QA.neighbours(i, U, 4, 9), key=lambda j: abs(j - i)); js = ([j for j in N if j not in q] or N)[:2]; W = np.mean([QA.warped(i, j) for j in js if QA.get(j) is not None], 0) if QA.get(i) is not None else None
        if W is None: continue
        cur = QA.get(i)[0]; s0 = s1 = QA.iou(cur, W); best, tag = None, "kept"; ys, xs = np.nonzero(W > .5); b = [xs.min() * QA.S, ys.min() * QA.S, (xs.max() + 1) * QA.S, min((ys.max() + 1) * QA.S, PL.FH)]; o0 = PL.box_at(i); b = [min(b[0], o0[0]) if b[0] > o0[0] + 400 else b[0], b[1], b[2], min(b[3], o0[3] + 200)]
        for r, mg in enumerate(ROUNDS):
            B = [QA.spots(m, 4) for m in ((W > .65) & (cur < .5), (cur > .5) & (W < .25))]; on, off = [[p[:2] for p in v] for v in B]
            if s1 > .95 or max([p[2] for v in B for p in v], default=0) < (150 if r == 0 else 90): break
            o = SF.run_frame(S, i, b, True, (on, off), mg)
            if "det" not in o: continue
            m = QA.canvas(MK.combine(o), o["cb"]); s = QA.iou(m, W)
            if s > s1 + .004: best, s1, tag, cur = o, s, f"round {r + 1}", m
        if best is not None: t = MK.FIX / f"tmp{k}.npz"; np.savez_compressed(t, **best); t.rename(MK.FIX / f"{i:04d}_parts.npz")
        log[i] = (round(s0, 3), round(s1, 3), tag); print(f"[fix{k}] {c + 1}/{len(todo)} f{i} t{i / PL.FPS:.2f} {s0:.3f} -> {s1:.3f} {tag} ({(time.time() - t0) / (c + 1):.0f}s/picture)", flush=True)
    (WORK / f"sam_fix_{k}.json").write_text(json.dumps(log)); print(f"[fix{k}] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int, nargs="?", default=0); ap.add_argument("n", type=int, nargs="?", default=1); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--frames"); a = ap.parse_args(); main(a.k, a.n, a.threads, [int(x) for x in a.frames.split(",")] if a.frames else None)
