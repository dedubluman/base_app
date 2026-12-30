"""crust answer of single far frames asked again (SAM, CPU, the frame's own pixels) where the zone split jumps against its neighbours; the neighbours' split only places the clicks. python -m shell.recrust threads frames... -> sam_fix/IIII.npz"""
import sys
from shell.sam import *
from shell import stable as ST, zcache as ZC
from shell.masks import zones, load, LG
def d3(m, r): return cv2.dilate(m.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
def zpatch(k):
    """zones of a frame in the locked view (4 channels)"""
    i = ST.U[k]; S, R, Z, a, kb, (X0, Y0, w, h) = ZC.get(i); p = ST.POSE[k]; an = np.radians(p[2]); s = ST.SZ[k] * np.exp(p[3]); A = np.array([[np.cos(an), -np.sin(an)], [np.sin(an), np.cos(an)]]) * s; t = np.array(p[:2]) - A @ [ST.C0, ST.C0]; M = np.load(WORK / "cam.npz")["M"][i]; o = origin(i); B = M[:, :2] @ A; b = M[:, :2] @ (t + .5) + M[:, 2] - [o[0] + X0, o[1] + Y0] - .5; return np.stack([cv2.warpAffine(Z[c] * a, np.c_[B, b], (ST.P, ST.P), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for c in ZC.ZK], -1)
def share(z): a = z["a"]; t = max(float(a.sum()), 1); return np.array([float((z["zone"][k] * a).sum()) / t for k in ZC.ZK])
if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1])); cv2.setNumThreads(1); torch.set_flush_denormal(True); L = [int(v) for v in sys.argv[2:]]; S = Sam()
    for i in L:
        t0 = time.time(); k = ST.U.index(i); nb = [q for q in range(len(ST.U)) if 0 < abs(ST.U[q] - i) <= 7 and ST.U[q] not in L]; Z = np.stack([zpatch(q) for q in nb]); E = np.median(Z, 0); want = np.median([[float(z[..., c].sum() / max(z.sum(), 1)) for c in range(4)] for z in Z], 0); o = load(i); X0, Y0, ww, hh = [int(v) for v in o["win"]]; S.image(view(den(i)[Y0:Y0 + hh, X0:X0 + ww]), text=False); g = {c: ST.grid_of(E[..., j], k, o["win"]) for j, c in enumerate(ZC.ZK)}; now = share(zones(i, None, dict(o))); best = (np.abs(now - want).sum(), None, now); out = ~d3(sum(g.values()) > .5, 9); tried = 0
        cur = dict(o)
        for c_, P0, N0 in (("aper", g["aper"] > .5, (g["crust"] > .6, g["bowl"] > .6)), ("crust", g["crust"] > .6, (g["aper"] > .5, g["bowl"] > .6))):
            keep = None
            for np_, nn_ in ((2, 5), (4, 8), (8, 12)):
                er = P0 if c_ == "aper" else cv2.erode(P0.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; P_ = deep(er, np_, .6, 1.4); N_ = deep(N0[0], nn_, .8, 1.5) + deep(N0[1], 3, 1., 1.6) + deep(out, 3)
                if not P_: continue
                for z in list(S.refine(None, P_, N_, multi=True)[0]) + [S.refine(LG(o[c_]) if (o[c_] > 0).any() else None, P_, N_)[0]]:
                    q = {**cur, c_: q8(z)}; s = share(zones(i, None, q)); c = np.abs(s - want).sum(); tried += 1
                    if c < best[0] - 1e-3: best = (c, True, s); keep = q8(z)
            if keep is not None: cur[c_] = keep
        f = lambda v: (100 * v).round().astype(int).tolist(); print(i, "bowl/aperture/rim/crust % wanted", f(want), "was", f(now), "->", f(best[2]), f"{tried} answers {time.time() - t0:.1f}s", flush=True)
        if best[1] is not None: np.savez_compressed(WORK / f"sam_fix/t{i}.npz", **cur); (WORK / f"sam_fix/t{i}.npz").rename(WORK / f"sam_fix/{i:04d}.npz")
