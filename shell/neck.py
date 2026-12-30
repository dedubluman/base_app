"""bowl masks that run past the neck into the white ridge (it would turn amber): ask SAM again on the same frame with clicks on both sides of the neck.
python -m shell.neck list | run [threads]   -> work/neck.json, sam_fix/IIII.npz"""
import sys
from multiprocessing import Pool
from shell.sam import *
from shell.masks import LG, solid, load
def coord(o):
    """position along the bowl -> tip axis, 0..1 over the shell"""
    sh = solid((LG(o["shell"]) + LG(o["shell2"])) > 0); e = np.array(o["axis"], float); e /= np.hypot(*e); ys, xs = np.nonzero(sh); lo, hi = np.percentile(np.stack([xs, ys], 1) @ e, [.5, 99.5]); yy, xx = np.mgrid[:288, :288]; return (xx * e[0] + yy * e[1] - lo) / (hi - lo), sh, hi - lo
def end(b, T): b = solid(b); return float(np.percentile(T[b], 98)) if b.sum() > 20 else 9.
def one(i): cv2.setNumThreads(1); o = load(i); T, sh, D = coord(o); b = solid(o["bowl"] > 0); return int(i), round(end(b, T), 3), round(float((b & (T > .6)).sum() / b.sum()), 3)
def listed():
    with Pool(4) as P: R = P.map(one, used())
    U, E, X = np.array(R).T; g = E <= .605; bad = [int(i) for i, e in zip(U, E) if e > .605]; good = {int(i): round(float(np.median(E[g][np.argsort(np.abs(U[g] - i))[:9]])), 3) for i in bad}; return good, R
if __name__ == "__main__":
    bad, R = listed(); print(len(bad), "bowls past the neck", {i: (e, x) for i, e, x in R if i in bad})
    if sys.argv[1] == "run":
        torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4); cv2.setNumThreads(1); torch.set_flush_denormal(True); S = Sam(); iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1)); lg = WORK / "neck.json"; seen = json.loads(lg.read_text()) if lg.exists() else {}
        for i, t in bad.items():
            if str(i) in seen: continue
            t0 = time.time(); o = load(i); T, sh, D = coord(o); b = solid(o["bowl"] > 0); X0, Y0, ww, hh = [int(v) for v in o["win"]]; S.image(view(den(i)[Y0:Y0 + hh, X0:X0 + ww])); core = solid(b & (T < t + .01)); past = b & (T > t + .025); pos = deep(core, 3); neg = deep(past, 2, .8) if past.sum() > 4 else []; out = deep(~(cv2.dilate(sh.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0), 2); cut = np.where(core, np.maximum(LG(o["bowl"]), 1.), np.minimum(LG(o["bowl"]), -3.)); C = []
            for P, N_ in ((pos[:1], neg), (pos, neg), (pos, neg + out)): mm, _i, _ = S.refine(None, P, N_, multi=True); C += list(mm)
            for P, N_ in ((pos[:1], neg), (pos, neg)): z, _i, _ = S.refine(cut, P, N_); C += [z]; z, _i, _ = S.refine(z, P, N_); C += [z]
            q = [(iou(solid(z > 0), core) - 3 * max(end(z > 0, T) - t - .02, 0) if (z > 0).any() else -9) for z in C]; k = int(np.argmax(q)); z = C[k]; e = end(z > 0, T); ok = q[k] > .85 and e < t + .035
            if not ok: z = cut; e = end(z > 0, T)          # SAM's own bowl of this frame, ended at the neck
            rest = b & ~(cv2.dilate((z > 0).astype(np.uint8), E3) > 0) & sh; az = LG(o["aper"])
            if rest.sum() > 6: mm, _i, _ = S.refine(None, deep(rest, 1, .8), deep(z > 0, 2), multi=True); c = [v for v in mm if (v > 0).sum() < .2 * sh.sum() and ((v > 0) & (z > 0)).sum() < .15 * max((v > 0).sum(), 1)]; v = max(c, key=lambda v: iou((v > 0), rest)) if c else np.full((288, 288), -15., np.float32); az = np.maximum(np.maximum(np.where(z > 0, -15., az), np.where(z > 0, -15., v)), np.where(rest, 2., -15.))
            o["bowl"], o["aper"] = q8(z), q8(az); np.savez_compressed(WORK / f"sam_fix/{i:04d}.npz", **o); seen[str(i)] = [round(q[k], 3), bool(ok), round(e, 3), t]; lg.write_text(json.dumps(seen)); print(i, "sam" if ok else "cut", round(q[k], 3), "end", round(e, 3), "wanted", t, "aper", int((az > 0).sum()), f"{time.time() - t0:.1f}s", flush=True)
