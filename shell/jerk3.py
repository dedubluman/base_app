"""steadiness of the shell in a finished video, second method: every decoded frame against the next one, the one after and the third (exhaustive masked correlation, roll search limited, stronger smoothing on the blurred opening), path by least absolute deviations over all pairs. A wrong match of one blurred pair is outvoted by the others. python -m shell.jerk3 [file] [maskdir] [a b] -> work/jerk3_NAME.json"""
import sys, json
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.jerk import dec, wt
from shell import lock as LO, lockcheck as LC
from shell.trim import path
from shell.timemap import build as tm
P, C0 = LO.P, LO.C0
def crop(L, p, s, r, sg):
    a = np.radians(r); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s; b = p - R @ [C0, C0]; fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP; I = cv2.warpAffine(L, np.c_[R, b], (P, P), flags=fl).astype(np.float32); ok = (cv2.warpAffine(np.full(L.shape, 255, np.uint8), np.c_[R, b], (P, P), flags=fl) > 252).astype(np.float32); return LO.norm(I, ok, *sg), ok
def job(a):
    F, D, j0, n, pose, sz = a; cv2.setNumThreads(1); u = tm()[0]; X = dec(F, j0, min(n + 3, 450 - j0)); Y = [(np.sqrt(np.clip(luma(x.astype(np.float32) / 255), 0, 1)) * 255 + .5).astype(np.uint8) for x in X]; R = []
    for k in range(min(n, 449 - j0)):
        j = j0 + k; sg = (3., 18.) if j < 62 else (2.2, 14.); A, oa = crop(Y[k], pose[j], sz[j], 0., sg); w = LO.patch(wt(u[j], D)[..., 1].astype(np.float32), np.r_[pose[j], 0, 0], sz[j])
        for q in (1, 2, 3) if j < 90 else (1, 2):
            if j + q > 449: continue
            v = LC.match(A, oa, w, lambda r: crop(Y[k + q], pose[j + q], sz[j], r, sg), sz[j], np.arange(-1.5, 1.51, .5) if j < 90 else np.arange(-1., 1.01, .5), .3); R.append((j, j + q, *v))
    return R
def report(R, pose, name="", a=0, b=450):
    R = np.array(R); pr = R[:, :2].astype(int); p = path(R[:, 2:6], pr, np.array([0, 1., .6, .4])[pr[:, 1] - pr[:, 0]]); full = np.c_[p[:, :2] + pose, p[:, 2]]; g = lambda v: G(v, 4., axis=0, mode="nearest"); dv = full - g(full); st = np.diff(full, axis=0); sd = st - g(st); h, s = np.hypot(*dv[:, :2].T), np.hypot(*sd[:, :2].T); run = lambda q: [(int(v[0]), int(v[-1])) for v in np.split(np.flatnonzero(q), np.flatnonzero(np.diff(np.flatnonzero(q)) > 3) + 1)] if q.any() else []
    one = R[pr[:, 1] - pr[:, 0] == 1]; print(name, f"path off its sigma-4 course: max {h.max():.2f} px at {int(h.argmax())}, p95 {np.percentile(h, 95):.2f}, > 1.5 at {run(h > 1.5)}\n   step off the smoothed motion: max {s.max():.2f} px at {int(s.argmax())}, p95 {np.percentile(s, 95):.2f}, > 1.5 at {run(s > 1.5)}\n   roll off its course: max {np.abs(dv[:, 2]).max():.2f} deg at {int(np.abs(dv[:, 2]).argmax())}, > .3 at {run(np.abs(dv[:, 2]) > .3)} | match score p5/median {np.percentile(one[:, 5], 5):.2f}/{np.median(one[:, 5]):.2f}"); return full, dv, sd
if __name__ == "__main__":
    F = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "output/shell_graded_9x16_v2.mp4"); D = sys.argv[2] if len(sys.argv) > 2 else "grdw2"; u = tm()[0]; cen = []; siz = []
    for j in range(450): S = wt(u[j], D)[::4, ::4, 1] > .5; ys, xs = np.nonzero(S); cen.append((xs.mean() * 4 + 1.5, ys.mean() * 4 + 1.5)); siz.append(max(np.ptp(xs), np.ptp(ys)) * 4)
    pose = G(np.array(cen), 6., axis=0, mode="nearest"); sz = np.exp(G(np.log(np.array(siz) * 1.3 / P), 6., mode="nearest"))
    with Pool(int(os.environ.get("PROCS", 4))) as Q: R = sum(Q.map(job, [(F, D, j, min(10, 449 - j), pose, sz) for j in range(0, 449, 10)], chunksize=1), [])
    (WORK / f"jerk3_{Path(F).stem}.json").write_text(json.dumps(dict(R=np.array(R).tolist(), pose=pose.tolist()))); report(R, pose, Path(F).stem)
