"""closed loop on the camera: raw pictures through cam2.npz, every output against the next one and the one after (exhaustive masked correlation), path by least absolute deviations, its fast part (path minus sigma 4) goes back into the camera as a correction in output time.
python -m shell.trim [rounds] [reset] -> work/trim.npz, work/cam2.npz"""
import sys, json, time
from multiprocessing import Pool
from shell.lock import *
from shell import lockcheck as LC, cam2 as C2, preview as PV
gaussian_filter1d_ = lambda v: G(v, 4., axis=0, mode="nearest"); 
if (WORK / "stab_G2.json").exists():      # the graded frames of version 2 (stabg.py) once they exist: what a tracker sees in the end. The look of version 1 carries its mask errors into the camera
    LL, LC.GS = [np.load(WORK / f"stab_{n}2.npy", mmap_mode="r") for n in "GS"]; PV.M1 = np.load(WORK / json.loads((WORK / "stab_G2.json").read_text())["cam"])["M"]
u = tm()[0]; IDX = {i: k for k, i in enumerate(U)}
def setup(M2, plan):
    global REL, PP, SS; REL = {i: PV.rel(M2, i) for i in U}; PP = np.c_[np.interp(np.arange(450.), J, plan["Dx"]), np.interp(np.arange(450.), J, plan["Dy"])]; SS = np.interp(np.arange(450.), J, np.load(WORK / "lock.npz")["sz"])
def pic(j, r=0., mask=False, src=None):
    i = int(np.floor(u[j])); t = u[j] - i; a = np.radians(r); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * SS[j]; o = 0; ok = None; full = np.full((OH, OW), 255, np.uint8) if not mask else None
    for q, w in ((i, 1 - t), (i + 1, t)):
        if w <= 0: continue
        T = REL[q]; A = T[:, :2] @ R; b = T[:, :2] @ (PP[j] - R @ [C0, C0]) + T[:, 2]; fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        if mask: o = o + w * cv2.warpAffine(np.array(LC.GS[IDX[q]]), np.c_[A * .5, (b + .5) * .5 - .5], (P, P), flags=fl).astype(np.float32) / 255; continue
        o = o + w * cv2.warpAffine(src[q], np.c_[A, b], (P, P), flags=fl).astype(np.float32); k = cv2.warpAffine(full, np.c_[A, b], (P, P), flags=fl) > 252; ok = k if ok is None else ok & k
    return o if mask else (norm(o, ok.astype(np.float32), *((3., 18.) if j < 62 else (2.2, 14.))), ok.astype(np.float32))
def get(j): i = int(np.floor(u[j])); return {q: np.array(LL[IDX[q]]) for q in (i, i + 1) if q in IDX and (q == i or u[j] > i)}
def pair(a):
    j, d, fast = a; cv2.setNumThreads(1); A, oa = pic(j, src=get(j)); s2 = get(j + d); R, f = (np.arange(-4, 4.01, .5), .5) if fast == 2 else (np.arange(-1.5, 1.51, .5), .3) if fast else (np.array([-.5, 0., .5]), .3); return LC.match(A, oa, pic(j, mask=True), lambda r: pic(j + d, r, src=s2), SS[j], R, f)
def path(R, pr, wd, it=25):
    """R: (n, 3) steps for pairs pr -> (450, 3) path"""
    a, b = pr.T; q = np.clip((R[:, 3] - .5) / .4, .05, 1) ** 2 * wd; w = q.copy()
    for _ in range(it): L = np.zeros((450, 450)); np.add.at(L, (a, a), w); np.add.at(L, (b, b), w); np.add.at(L, (a, b), -w); np.add.at(L, (b, a), -w); L[0, 0] += 1; g = np.zeros((450, 3)); np.add.at(g, b, w[:, None] * R[:, :3]); np.add.at(g, a, -w[:, None] * R[:, :3]); e = np.linalg.solve(L, g); r = e[b] - e[a] - R[:, :3]; w = q / np.maximum(np.hypot(np.hypot(r[:, 0], r[:, 1]) / .6, r[:, 2] / .2), .3)
    return e
if __name__ == "__main__":
    n_ = int(sys.argv[1]) if len(sys.argv) > 1 else 1; f = WORK / "trim.npz"
    if "reset" in sys.argv or not f.exists(): np.savez(f, t=np.zeros((450, 3)))
    if "again" in sys.argv: np.savez(f, t=np.load(f)["t"])      # keep the correction, forget the measurements behind it
    for it in range(n_ + 1):
        M, I, bad = C2.build(it == 0); np.savez(WORK / "cam2.npz", M=M); (WORK / "plan2.json").write_text(json.dumps({k: np.asarray(v).round(4).tolist() for k, v in I.items()}))
        if it == n_ and "last" not in sys.argv: break
        t0 = time.time(); setup(M, I); wide = it == 0 and "narrow" not in sys.argv; pr = np.array([(j, j + d) for d in (1, 2, 3) for j in range(450 - d) if d == 1 or j < 90])
        with Pool(int(os.environ.get("PROCS", 4))) as Q: R = np.array(Q.map(pair, [(int(a), int(b - a), (2 if wide else 1) if a < 90 else 0) for a, b in pr], chunksize=8))
        p = path(R, pr, np.array([0, 1., .6, .4])[pr[:, 1] - pr[:, 0]]); full = p + np.c_[PP, np.zeros(450)]; dev = full - gaussian_filter1d_(full); a1 = R[:449]; st = a1[:, :3] + np.diff(np.c_[PP, np.zeros(450)], axis=0); sd = st - G(st, 4., axis=0, mode="nearest"); h, s = np.hypot(dev[:, 0], dev[:, 1]), np.hypot(sd[:, 0], sd[:, 1]); run = lambda q: [(int(v[0]), int(v[-1])) for v in np.split(np.flatnonzero(q), np.flatnonzero(np.diff(np.flatnonzero(q)) > 3) + 1)] if q.any() else []
        print(f"round {it} {time.time() - t0:.0f}s | step off its course max {s.max():.2f} at {int(s.argmax())} p95 {np.percentile(s, 95):.2f} > 1.5: {run(s > 1.5)} | path off sigma 4 max {h.max():.2f} at {int(h.argmax())} p95 {np.percentile(h, 95):.2f} | roll {np.abs(dev[:, 2]).max():.2f} at {int(np.abs(dev[:, 2]).argmax())} p95 {np.percentile(np.abs(dev[:, 2]), 95):.2f} | crop outside: {len(bad)}", flush=True)
        if it == n_: break
        plan = np.c_[np.interp(np.arange(450.), J, I["Px"]), np.interp(np.arange(450.), J, I["Py"]), np.zeros(450)]      # the course as planned, without the correction
        pdv = plan - gaussian_filter1d_(plan); d_ = np.load(f); t = d_["t"]; c = dev - pdv; c[:, 2] = dev[:, 2]; D_ = np.concatenate([d_["D"] if "D" in d_ else np.zeros((0, 450, 3)), (c * [1, 1, -1] - t)[None]]); np.savez(f, t=-np.median(D_, 0) if len(D_) > 2 else -D_.mean(0), D=D_)      # every round measures the camera without correction once more; the median of all rounds is used
