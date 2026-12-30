"""fresh SAM prompts (CPU) for the frames whose outline or bowl leaves the guide by a whole chunk: clicks on the chunk and around it, on the frame's own pixels; the guide only places clicks and picks among SAM's answers.
python -m shell.again min_percent [threads] [frames...]  -> sam_fix/IIII.npz, work/again.json"""
import sys
from shell.sam import *
from shell.masks import LG, solid, load
from shell import guide as GU
if __name__ == "__main__":
    pmin = float(sys.argv[1]); torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4); cv2.setNumThreads(1); torch.set_flush_denormal(True); U = GU.U; J = {int(k): v for k, v in json.loads((WORK / "guide.json").read_text()).items()}; GS, GB = [np.load(WORK / f"guide_{c}.npy", mmap_mode="r") for c in "SB"]; lg = WORK / "again.json"; seen = json.loads(lg.read_text()) if lg.exists() else {}; (WORK / "sam_fix").mkdir(exist_ok=True); iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1)); want = [int(v) for v in sys.argv[3:]]
    def share(i, c): ar = 4 * (GS[U.index(i)] > 127).sum(); return 100 * sum(q[2] for q in J.get(i, {}).get(c, [])) / ar
    todo = want or [i for i in sorted(J) if (share(i, "S") >= pmin or share(i, "B") >= pmin * .7) and str(i) not in seen]; print(len(todo), "frames", flush=True); S = Sam()
    for i in todo:
        t0 = time.time(); k = U.index(i); o = load(i); g_ = GS[k] > 127; ys, xs = np.nonzero(g_); q = cv2.transform(np.float32([[[x, y] for x in (xs.min(), xs.max()) for y in (ys.min(), ys.max())]]), GU.grid2half(i, o["win"]).astype(np.float32))[0]; tight = bool(q.min() < 6 or q.max() > 281)
        # the close-up window cuts the shell: whole new pass with a wider one
        if tight: o = picture(S, i, 1.75, {}); q = cv2.transform(np.float32([[[x, y] for x in (xs.min(), xs.max()) for y in (ys.min(), ys.max())]]), GU.grid2half(i, o["win"]).astype(np.float32))[0]
        else: X0, Y0, ww, hh = [int(v) for v in o["win"]]; S.image(view(den(i)[Y0:Y0 + hh, X0:X0 + ww]))
        gS, gB = [GU.to_grid(g[k], i, o["win"]) > 127 for g in (GS, GB)]; own = .5 * (np.clip(LG(o["shell"]), -8, 8) + np.clip(LG(o["shell2"]), -8, 8)); d3 = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((r, r), np.uint8)) > 0; A = gS.sum(); lim = max(1.5, .010 * np.sqrt(A) + 1)
        off = lambda z, g: sum(a for _, t, a, _ in GU.blobs(solid(z > 0) != g, lim)) / max(A, 1) if (z > 0).any() else 9.; sc = lambda z, g: 1 - iou(solid(z > 0), g) + 2 * off(z, g) if (z > 0).any() else 9.; r = {}
        mi, ex = gS & ~solid(own > 0), solid(own > 0) & ~gS; pc = [p for b, t, a, c in GU.blobs(mi, lim)[:3] for p in deep(b, 1, .6)]; nc = [p for b, t, a, c in GU.blobs(ex, lim)[:3] for p in deep(b, 1, .6)]; P = deep(gS, 4) + pc; N = deep(~d3(gS, 13), 4) + nc; bx = [float(np.clip((v + e) / 288, 0, 1)) for v, e in ((q[:, 0].min(), -.5), (q[:, 1].min(), -.5), (q[:, 0].max(), 1.5), (q[:, 1].max(), 1.5))]
        C = [own]
        if share(i, "S") >= pmin or tight or want:
            for B_ in (bx, None):
                mm, _i, _ = S.refine(None, P, N, B_, multi=True)
                for v in mm: C.append(v); z, _i, _ = S.refine(v, P, N, B_); C.append(z)
            z, _i, _ = S.refine(own, P, N); C.append(z); z, _i, _ = S.refine(z, P, N); C.append(z)
            e = [sc(z, gS) for z in C]; b = int(np.argmin(e)); r["S"] = (round(e[0], 3), round(e[b], 3), b, round(off(C[0], gS), 3), round(off(C[b], gS), 3))
            if b: o["shell"] = o["shell2"] = q8(C[b])
        sh = solid(LG(o["shell"]) > 0); bo = LG(o["bowl"])
        if share(i, "B") >= pmin * .5 or tight or want:
            mi, ex = gB & ~solid(bo > 0), solid(bo > 0) & ~gB; pc = [p for b, t, a, c in GU.blobs(mi, lim)[:2] for p in deep(b, 1, .6)]; nc = [p for b, t, a, c in GU.blobs(ex, 1.2)[:3] for p in deep(b, 1, .6)]; ring = sh & ~d3(gB, 5); P = deep(gB, 3) + pc; N = deep(ring, 4, 1.) + nc; C = [bo]
            for a_, b_ in ((deep(gB, 1), nc), (P, N), (P, nc + deep(~d3(sh, 9), 2))): mm, _i, _ = S.refine(None, a_, b_, multi=True); C += list(mm)
            z, _i, _ = S.refine(bo, P, N); C.append(z); z, _i, _ = S.refine(z, P, N); C.append(z); e = [sc(z, gB) for z in C]; b = int(np.argmin(e)); r["B"] = (round(e[0], 3), round(e[b], 3), b, round(off(C[0], gB), 3), round(off(C[b], gB), 3))
            if b: o["bowl"] = q8(C[b])
        if tight or any(v[2] for v in r.values()): np.savez_compressed(WORK / f"sam_fix/{i:04d}.npz", **o)
        seen[str(i)] = dict(tight=tight, **r); lg.write_text(json.dumps(seen)); print(i, "new window" if tight else "", r, f"{time.time() - t0:.1f}s", flush=True)
