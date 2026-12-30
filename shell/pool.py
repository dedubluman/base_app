"""many SAM answers (CPU) on a disputed frame's own pixels; the expectation of stable.py only says where to click. python -m shell.pool threads [frames...] -> work/cand/IIII.npz: win, S (n,288,288) and B logits x 8"""
import sys
from shell.sam import *
from shell import stable as ST
from shell.masks import solid
def d3(m, r): return cv2.dilate(m.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
def todo():
    D = json.loads((WORK / "stable.json").read_text()); s = {int(i): sum(q[2] for q in v["S"]) + .3 * sum(q[2] for q in v["B"]) for i, v in D.items() if sum(q[2] for q in v["S"]) >= .8 or sum(q[2] for q in v["B"]) >= 1.6}; zone = lambda i: 0 if 183 <= i < 420 else 1 if i >= 420 else 2; return sorted(s, key=lambda i: (zone(i), -s[i]))
if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1])); cv2.setNumThreads(1); torch.set_flush_denormal(True); (WORK / "cand").mkdir(exist_ok=True); L = [int(v) for v in sys.argv[2:]] or [i for i in todo() if not (WORK / f"cand/{i:04d}.npz").exists()]; ES, EB = [np.load(WORK / f"stable_{c}.npy", mmap_mode="r") for c in "SB"]; print(len(L), "frames", L, flush=True); S = Sam()
    for i in L:
        t0 = time.time(); k = ST.U.index(i); o = ST.read(i); g = np.array(ES[k]) > 127; ys, xs = np.nonzero(g); f = lambda win: cv2.transform(np.float32([[[x, y] for x in (xs.min(), xs.max()) for y in (ys.min(), ys.max())]]), cv2.invertAffineTransform(cv2.invertAffineTransform(ST.grid2patch(k, win))).astype(np.float32))[0]; q = f(o["win"]); tight = bool(q.min() < 6 or q.max() > 281)
        if tight: o = picture(S, i, 1.75, {}); q = f(o["win"])
        else: X0, Y0, ww, hh = [int(v) for v in o["win"]]; S.image(view(den(i)[Y0:Y0 + hh, X0:X0 + ww]), text=False)
        gS, gB = [ST.grid_of(np.array(E[k]), k, o["win"]) > 127 for E in (ES, EB)]; own, bo = ST.logit(o, "S"), ST.logit(o, "B"); chunk = lambda m, lim: [p for b, t, a, c in ST.blobs(m, lim)[:4] for p in deep(b, 1, .6)]; lim = max(1.2, .007 * np.sqrt(gS.sum()) + .6); bx = [float(np.clip((v + e) / 288, 0, 1)) for v, e in ((q[:, 0].min(), -.5), (q[:, 1].min(), -.5), (q[:, 0].max(), 1.5), (q[:, 1].max(), 1.5))]; out = ~d3(gS, 11); A, B = [own], [bo]
        for np_, nn_, wide in ((4, 4, 9), (8, 8, 5), (14, 10, 5)):
            pc, nc = chunk(gS & ~solid(own > 0), lim), chunk(solid(own > 0) & ~gS, lim); P_ = deep(cv2.erode(gS.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, np_, 1.5, 1.6) + pc; N_ = deep(~d3(gS, wide), 3) + deep(d3(gS, 31) & ~d3(gS, wide), nn_, 1., 1.6) + nc
            for b_ in (bx, None):
                mm, _i, _ = S.refine(None, P_, N_, b_, multi=True)
                for v in mm:
                    A.append(v)
                    if np_ < 14: z, _i, _ = S.refine(v, P_, N_, b_); A.append(z)
            z, _i, _ = S.refine(own, P_, N_); A.append(z); pc, nc = chunk(gS & ~solid(z > 0), lim), chunk(solid(z > 0) & ~gS, lim); z, _i, _ = S.refine(z, P_ + pc, N_ + nc); A.append(z)
        sh = gS; ring = sh & ~d3(gB, 5); far = ~d3(sh, 9)
        for np_, nn_ in ((1, 0), (3, 4), (6, 8), (10, 12)):
            pc, nc = chunk(gB & ~solid(bo > 0), 1.2), chunk(solid(bo > 0) & ~gB, 1.2); P_ = deep(cv2.erode(gB.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, np_, 1., 1.6) + (pc if nn_ else []); N_ = (deep(ring, nn_, 1., 1.6) if nn_ else []) + nc + (deep(far, 2) if nn_ > 4 else [])
            if not P_: continue
            mm, _i, _ = S.refine(None, P_, N_, multi=True); B += list(mm); z, _i, _ = S.refine(bo, P_, N_); B.append(z)
        d = {k_: v for k_, v in o.items() if k_ not in ("shell", "shell2", "bowl")} if tight else {}; np.savez_compressed(WORK / f"cand/t{i}.npz", win=o["win"], S=np.stack([q8(z) for z in A]), B=np.stack([q8(z) for z in B]), tight=tight, **{k_: v for k_, v in d.items() if k_ != "win"}); (WORK / f"cand/t{i}.npz").rename(WORK / f"cand/{i:04d}.npz"); print(i, "new window" if tight else "", len(A), len(B), f"{time.time() - t0:.1f}s", flush=True)
