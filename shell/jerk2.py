"""steadiness of the shell in a finished video by exhaustive masked correlation between consecutive decoded frames (no start value, no local minimum). Steps are measured around the planned course (plan2.json), so the planned slide counts as motion too. python -m shell.jerk2 [file] [maskdir] -> work/jerk2_NAME.json"""
import sys, json
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.jerk import dec, wt
from shell import lock as LO, lockcheck as LC
from shell.timemap import build as tm
def job(a):
    F, D, j0, n, pose, sz = a; cv2.setNumThreads(1); u = tm()[0]; X = dec(F, j0, n + 1); LC.POSE, LC.SZ = pose, sz; LC.LL = [None] * j0 + [(np.sqrt(np.clip(luma(x.astype(np.float32) / 255), 0, 1)) * 255 + .5).astype(np.uint8) for x in X]; R = []; ims = {}
    for k in range(min(n, len(X) - 1)): j = j0 + k; A, oa = LC.img(j); w = patch_(wt(u[j], D)[..., 1], pose[j], sz[j]); R.append((j, *LC.match(A, oa, w, j + 1, sz[j])))
    return R
def patch_(m, p, s): return LO.patch(m.astype(np.float32), p, s)
def report(R, pose, name=""):
    R = np.array(R); th = np.radians(pose[:-1, 2]); st = np.diff(pose[:, :3], axis=0) + np.c_[np.cos(th) * R[:, 1] - np.sin(th) * R[:, 2], np.sin(th) * R[:, 1] + np.cos(th) * R[:, 2], R[:, 3]]; sd = st - G(st, 4., axis=0, mode="nearest"); p = np.cumsum(np.r_[np.zeros((1, 3)), st], 0); pd = p - G(p, 4., axis=0, mode="nearest"); a, b = np.hypot(*sd[:, :2].T), np.hypot(*pd[:, :2].T); run = lambda q: [(int(v[0]), int(v[-1])) for v in np.split(np.flatnonzero(q), np.flatnonzero(np.diff(np.flatnonzero(q)) > 3) + 1)] if q.any() else []
    print(name, f"step off the smoothed motion: max {a.max():.2f} px at {int(a.argmax())}, p95 {np.percentile(a, 95):.2f}, > 1.5 at {run(a > 1.5)}\n   path off its sigma-4 course: max {b.max():.2f} px at {int(b.argmax())}, p95 {np.percentile(b, 95):.2f}, > 1.5 at {run(b > 1.5)}\n   roll off its course: max {np.abs(pd[:, 2]).max():.2f} deg at {int(np.abs(pd[:, 2]).argmax())}, step max {np.abs(sd[:, 2]).max():.2f} at {int(np.abs(sd[:, 2]).argmax())}, > .3 at {run(np.abs(pd[:, 2]) > .3)} | match score p5/median {np.percentile(R[:, 4], 5):.2f}/{np.median(R[:, 4]):.2f}"); return a, b, pd[:, 2]
if __name__ == "__main__":
    F = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "output/shell_graded_9x16_v2.mp4"); D = sys.argv[2] if len(sys.argv) > 2 else "grdw2"; u = tm()[0]; cen = []; siz = []
    for j in range(450): S = wt(u[j], D)[::4, ::4, 1] > .5; ys, xs = np.nonzero(S); cen.append((xs.mean() * 4 + 1.5, ys.mean() * 4 + 1.5)); siz.append(max(np.ptp(xs), np.ptp(ys)) * 4)
    pose = np.c_[G(np.array(cen), 6., axis=0, mode="nearest"), np.zeros((450, 2))]; sz = np.exp(G(np.log(np.array(siz) * 1.3 / LO.P), 6., mode="nearest"))
    with Pool(int(os.environ.get("PROCS", 4))) as P: R = sum(P.map(job, [(F, D, j, min(10, 449 - j), pose, sz) for j in range(0, 449, 10)], chunksize=1), [])
    (WORK / f"jerk2_{Path(F).stem}.json").write_text(json.dumps(dict(R=np.array(R).tolist(), pose=pose.tolist()))); report(R, pose, Path(F).stem)
