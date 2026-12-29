"""acceptance, measured on frames decoded from the final MP4. python -m shell.accept [file]"""
import sys, json
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d as G
from shell.base import *
from shell.timemap import build as tm
from shell.masks import lab
F = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "output/shell_graded_9x16.mp4")
def dec(j0, n):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(j0 - .5, 0) / 30:.5f}", "-i", F, "-frames:v", str(n), "-vf", "scale=in_range=tv:out_range=full:in_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout; return np.frombuffer(p, np.uint8).reshape(-1, OH, OW, 3)
def wt(u): i = int(np.floor(u)); t = u - i; r = lambda k: np.load(WORK / f"grdw/{k:04d}.npy").astype(np.float32) / 255; return r(i) if t == 0 else (1 - t) * r(i) + t * r(i + 1)
def step(a, b, S):
    """shell motion between two decoded frames at the mask centre (LK on the shell, forward-backward checked), px"""
    g = lambda v: (np.clip(luma(v.astype(np.float32) / 255), 0, 1) * 255).astype(np.uint8); A, B = g(a), g(b); p = cv2.goodFeaturesToTrack(A, 400, .01, 5, mask=cv2.erode((S > .5).astype(np.uint8), np.ones((5, 5), np.uint8)) * 255, blockSize=7)
    if p is None or len(p) < 8: return [float("nan")] * 2
    d = dict(winSize=(31, 31), maxLevel=3, criteria=(3, 40, .003)); r, s, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **d); q, s2, _ = cv2.calcOpticalFlowPyrLK(B, A, r, None, **d); ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(q - p).max((1, 2)) < .5)
    if ok.sum() < 6: return [float("nan")] * 2
    mo = cv2.moments(S); c = np.float32([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]); M, _ = cv2.estimateAffinePartial2D(p[ok, 0] - c, r[ok, 0] - c, ransacReprojThreshold=2.); return M[:, 2].tolist()
def chunk(j0):
    cv2.setNumThreads(1); u = tm()[0]; X = dec(j0, 31); R = []
    for k in range(min(30, 450 - j0)):
        j = j0 + k; x = X[k].astype(np.float32) / 255; w = wt(u[j]); S = w[..., 1]; q = S > .5; L = lab(blur(x, 1.5)); f = lambda m: L[m].mean(0).tolist() if m.any() else [0, 0, 0]; hi = q & (L[..., 0] > 60); mo = cv2.moments(hi.astype(np.uint8), True); mc = cv2.moments(S); ys, xs = np.nonzero(q); y = luma(x)
        d = float(np.abs(X[k + 1].astype(np.int16) - X[k]).mean()) if k + 1 < len(X) else None; hf = y - blur(y, 1.); hz = blur(y, 1.) - blur(y, 2.); al = lambda m: float(np.sqrt(((hf + hz)[m] ** 2).mean()) * 255) if m.any() else 0.
        R.append(dict(j=j, step=step(X[k], X[k + 1], S) if k + 1 < len(X) else [0., 0.], u=float(u[j]), c=(mc["m10"] / mc["m00"], mc["m01"] / mc["m00"]), b=(mo["m10"] / max(mo["m00"], 1), mo["m01"] / max(mo["m00"], 1)), box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], bowl=f(hi), rest=f(q & ~hi), rock=f(w[..., 0] > .8), bed=f((w.sum(-1) < .1)), diff=d, hs=al(q), hr=al(w[..., 0] > .8), clip=float((y > .985).mean()), blk=float((y < .004).mean())))
    return R
if __name__ == "__main__":
    print(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,color_range,color_space,r_frame_rate,avg_frame_rate,nb_read_packets,duration", "-of", "compact", F], capture_output=True, text=True).stdout.strip())
    with Pool(4) as P: R = sum(P.map(chunk, range(0, 450, 30), chunksize=1), [])          # before OpenCV starts threads here: a forked pool would hang
    from shell.score import compare
    u = tm()[0]; print("dE / bands"); compare({a: dec(int(np.flatnonzero(u == k)[0]), 1)[0].astype(np.float32) / 255 for a, k in AB.items()}, True)
    (WORK / "accept.json").write_text(json.dumps(R)); g = lambda n: np.array([r[n] for r in R], float)
    for n in ("c", "b"): c = g(n); e = np.hypot(*(c - G(c, 6, axis=0, mode="nearest")).T); print("shell centre" if n == "c" else "bright bowl centre", "off smoothed path px: max", e.max().round(2), "p99", np.percentile(e, 99).round(2), "at", int(e.argmax()), "| x range", c[:, 0].min().round(1), c[:, 0].max().round(1))
    st = g("step")[:-1]; print("tracked shell: lost steps", int(np.isnan(st[:, 0]).sum())); path = np.cumsum(np.r_[[[0, 0]], np.nan_to_num(st)], 0); from scipy.signal import savgol_filter; e = np.hypot(*(path - savgol_filter(path, 25, 3, axis=0)).T); print("tracked shell off smoothed path px: max", e.max().round(2), "p99", np.percentile(e, 99).round(2), "median", np.median(e).round(2), "over 2 px at", np.flatnonzero(e > 2).tolist()[:40])
    b = g("box"); print("box margins min L/T/R/B", b[:, 0].min(), b[:, 1].min(), OW - 1 - b[:, 2].max(), OH - 1 - b[:, 3].max(), "| shell cut by the picture at source frames", [round(float(v), 1) for v in g("u")[b[:, 3] >= OH - 2][[0, -1]]] if (b[:, 3] >= OH - 2).any() else None, "(the source itself: 284-298)")
    d = np.array([r["diff"] for r in R[:-1]], float); print("frame difference min/median", d.min().round(2), np.median(d).round(2), "near-duplicates (<.25)", int((d < .25).sum()))
    for n in ("bowl", "rest", "rock", "bed"): v = g(n); e = np.abs(v - G(v, 3, axis=0, mode="nearest")); print("flicker", n, "Lab residual p99", np.percentile(e, 99, axis=0).round(2), "max", e.max(0).round(2), "at", e.argmax(0).tolist())
    s = g("u"); syn = s != np.floor(s)
    for n in ("hs", "hr"): v = g(n); r = v / G(v, 4, mode="nearest"); print("sharpness", n, "synthetic/real ratio", round(float(np.median(r[syn]) / np.median(r[~syn])), 3), "pulse p99", np.percentile(np.abs(r - 1), 99).round(3))
    print("clipped white max %", round(100 * max(r["clip"] for r in R), 3), "black max %", round(100 * max(r["blk"] for r in R), 2))
