"""acceptance of v2 on frames decoded from a finished MP4: outline ring, far frames, bowl against stone, change against v1 away from the outline. python -m shell.accept2 [file] [maskdir] [frames a b] -> work/accept2_NAME.json"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell.timemap import build as tm
from shell.masks import lab, sdf
from shell import outline as OL
from shell.jerk import dec, wt
V1 = str(REPO / "output/shell_graded_9x16.mp4"); FIX = (84, 420)
def wt4(u, d): i = int(np.floor(u)); t = u - i; r = lambda k: np.load(WORK / f"{d}/{k:04d}.npy").astype(np.float32) / 255; return r(i) if t == 0 else (1 - t) * r(i) + t * r(i + 1)
def cam_at(M, u): i = int(np.floor(u)); t = u - i; return M[i] if t == 0 else (1 - t) * M[i] + t * M[i + 1]
def chunk(a):
    F, D, j0, n = a; cv2.setNumThreads(1); u = tm()[0]; X = dec(F, j0, n); same = Path(F).resolve() == Path(V1).resolve(); X1 = None if same or j0 + n <= FIX[0] or j0 > FIX[1] else dec(V1, j0, n); M1 = np.load(WORK / "cam.npz")["M"]; M2 = np.load(WORK / "cam2.npz")["M"] if not same else M1; R = []
    for k in range(min(n, len(X))):
        j = j0 + k; w = wt4(u[j], D); S = w[..., 1] > .5; d = sdf(S).astype(np.float32); x = X[k].astype(np.float32) / 255; A = lab(x); L = A[..., 0]; r = dict(j=j, w=int(np.ptp(np.nonzero(S)[1])), ring=OL.ring(L, d), ridge=OL.ridge(L, d), prof=OL.contour(L, d)); rk = w[..., 0] > .6
        if w.shape[-1] > 2: cr = (w[..., 1] - w[..., 2] - w[..., 3] > .8) & (d > 3); bo = w[..., 2] > .5
        else: cr = None
        As = lab(blur(x, .8)); med = lambda m: np.median(As[m], 0).round(1).tolist() if m.sum() > 30 else None; r["rock"] = med(rk & (d < -8) & (d > -30)); r["edge_in"] = med((d > 0) & (d <= 4)); orange = (As[..., 2] > 14) & (As[..., 0] > 55); e = (d > .5) & (d <= 3.5); r["orange_edge"] = round(float(orange[e].mean()), 4)
        if cr is not None: r["crust"] = med(cr); r["crust_lo"] = round(float(np.percentile(As[cr][:, 0], 10)), 1) if cr.sum() > 30 else None; r["bowl"] = med(bo); r["bowl_gap"] = round(float(np.percentile(d[bo], .5)), 1) if bo.sum() > 30 else None
        r["border"] = [round(float(x[q].max() * 255), 1) for q in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1])]; r["black"] = [round(float((x[q].max(-1) < 6 / 255).mean()), 3) for q in (np.s_[:2], np.s_[-2:], np.s_[:, :2], np.s_[:, -2:])]
        if X1 is not None and FIX[0] <= j <= FIX[1]:
            T = np.linalg.inv(np.r_[cam_at(M1, u[j]), [[0, 0, 1]]]) @ np.r_[cam_at(M2, u[j]), [[0, 0, 1]]]; T[:2, 2] += T[:2, :2] @ [.5, .5] - .5; y = cv2.warpAffine(X1[k].astype(np.float32) / 255, T[:2], (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9,) * 3); ok = cv2.erode((y[..., 0] > -.5).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0; y = np.where(ok[..., None], y, x).clip(0, 1); e = np.linalg.norm(lab(blur(x, 2.)) - lab(blur(y, 2.)), axis=-1); far = ok & (np.abs(d) > 14); r["v1"] = [round(float(e[far].mean()), 2), round(float(np.percentile(e[far], 99)), 2), round(float(e[far & S].mean()), 2), round(float(e[far & S].max()) if (far & S).any() else 0, 1)]
        R.append(r)
    return R
def runs(q, gap=3): q = np.flatnonzero(q); return [(int(a[0]), int(a[-1])) for a in np.split(q, np.flatnonzero(np.diff(q) > gap) + 1)] if len(q) else []
def report(R):
    j = np.array([r["j"] for r in R]); g = np.array([r["ring"] for r in R], float); m = np.nanmax(g, 1); print(f"ring (limit +1): outline as is max {np.nanmax(g[:, 0]):.1f} at {j[int(np.nanargmax(g[:, 0]))]}, frames over 1: {int((g[:, 0] > 1).sum())}; moved -2..+3 px max {np.nanmax(m):.1f} at {j[int(np.nanargmax(m))]}, over 1: {int((m > 1).sum())} {[(int(j[a]), int(j[b])) for a, b in runs(m > 1)][:12]}")
    q = np.array([r["ridge"] for r in R], float); print(f"local ridge (> 5 L above both sides): share of the outline mean {100 * np.nanmean(q[:, 0]):.2f} % max {100 * np.nanmax(q[:, 0]):.1f} % at {j[int(np.nanargmax(q[:, 0]))]}; p95 height max {np.nanmax(q[:, 1]):.1f}")
    o = np.array([r["orange_edge"] for r in R]); print(f"orange within 3 px of the outline: max {100 * o.max():.1f} % at {j[int(o.argmax())]}, frames over 1 %: {[(int(j[a]), int(j[b])) for a, b in runs(o > .01)][:12]}")
    if "crust" in R[0]:
        far = [r for r in R if r["w"] <= 300]; print("far frames (<= 300 px):", len(far)); c = np.array([r["crust"] for r in far], float); rk = np.array([r["rock"] for r in far], float); jj = [r["j"] for r in far]; print("  crust L %.1f..%.1f median %.1f | a %.1f..%.1f | b %.1f..%.1f median %.1f | rock L %.1f..%.1f" % (c[:, 0].min(), c[:, 0].max(), np.median(c[:, 0]), c[:, 1].min(), c[:, 1].max(), c[:, 2].min(), c[:, 2].max(), np.median(c[:, 2]), rk[:, 0].min(), rk[:, 0].max()), "| L outside 35-43 at", [(jj[a], jj[b]) for a, b in runs((c[:, 0] < 35) | (c[:, 0] > 43))][:10])
        st = np.array([r["prof"][3] - r["prof"][4] for r in far]); print("  step across the outline (3 px in - 3 px out): %.1f..%.1f median %.1f" % (st.min(), st.max(), np.median(st)), "| bowl to outline, px (0.5 percentile): min %.1f" % min(r["bowl_gap"] for r in far if r["bowl_gap"] is not None))
        gp = np.array([np.nan if r["bowl_gap"] is None else r["bowl_gap"] for r in R]); print("bowl to outline, all frames: min %.1f at %d" % (np.nanmin(gp), j[int(np.nanargmin(gp))]))
    v = [(r["j"], *r["v1"]) for r in R if "v1" in r]
    if v: v = np.array(v); print(f"against v1, outputs 84-420, > 14 px from the outline (2 px blur): mean dE {v[:, 1].mean():.2f}, worst frame mean {v[:, 1].max():.2f} at {int(v[v[:, 1].argmax(), 0])}, p99 worst {v[:, 2].max():.2f}; inside the shell mean {v[:, 3].mean():.2f}, worst frame {v[:, 3].max():.2f} at {int(v[v[:, 3].argmax(), 0])}, worst pixel {v[:, 4].max():.1f}")
    b = np.array([r["border"] for r in R]).min(1); k = np.array([r["black"] for r in R]).max(1); print(f"borders: darkest border line peak {b.min():.0f}/255 at {j[int(b.argmin())]}, black share of the outer 2 px max {100 * k.max():.0f} % at {j[int(k.argmax())]}")
if __name__ == "__main__":
    F = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "output/shell_graded_9x16_v2.mp4"); D = sys.argv[2] if len(sys.argv) > 2 else "grdw2"; a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 450)
    print(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,color_range,color_space,avg_frame_rate,nb_read_packets,duration", "-of", "compact", F], capture_output=True, text=True).stdout.strip())
    with Pool(4) as P: R = sum(P.map(chunk, [(F, D, j, min(10, b - j)) for j in range(a, b, 10)], chunksize=1), [])
    (WORK / f"accept2_{Path(F).stem}.json").write_text(json.dumps(R)); report(R)
