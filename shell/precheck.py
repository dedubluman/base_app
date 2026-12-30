"""acceptance numbers on the graded frames before anything is encoded (new camera): ring test with the outline moved -2..+3 px, crust of the far shell, bowl gap, orange at the edge, contour lines outside. python -m shell.precheck frames|all [step] [dir] -> work/precheck.json"""
import sys, json, time
from multiprocessing import Pool
from shell.base import *
from shell import frames2 as F2, outline as OL, lines as LN
from shell.masks import lab, sdf
def one(i):
    cv2.setNumThreads(1); f = WORK / f"grd2/{i:04d}.npy"; y = f16(np.load(f)); w = np.load(WORK / f"grdw2/{i:04d}.npy").astype(np.float32) / 255; S = w[..., 1] > .5; d = sdf(S).astype(np.float32); L = lab(y)[..., 0]; s = lab(blur(y, .8)); cr = (w[..., 1] - w[..., 2] - w[..., 3] > .8) & (d > 3); bo = w[..., 2] > .5; e = (d > .5) & (d <= 3.5); med = lambda m: np.median(s[m], 0).round(1).tolist() if m.sum() > 30 else [None] * 3
    return dict(i=i, w=int(np.ptp(np.nonzero(S)[1])), ring=[float(v) for v in OL.ring(L, d)], ridge=[float(v) for v in OL.ridge(L, d)], crust=med(cr), rock=med((w[..., 0] > .6) & (d < -8) & (d > -30)), gap=round(float(np.percentile(d[bo], .5)), 1) if bo.sum() > 30 else None, orange=round(float(((s[..., 2] > 14) & (s[..., 0] > 55))[e].mean()), 4))
if __name__ == "__main__":
    U = [int(v) for v in sys.argv[1].split(",")] if sys.argv[1] != "all" else [int(i) for i in used()][::int(sys.argv[2]) if len(sys.argv) > 2 else 1]; U = [i for i in U if (WORK / f"grd2/{i:04d}.npy").exists()]; t = time.time()
    with Pool(4) as P: R = P.map(one, U, chunksize=2)
    from shell.timemap import build as tm
    j = np.interp([r["i"] for r in R], tm()[0], np.arange(450.)); (WORK / "precheck.json").write_text(json.dumps(R)); g = np.array([r["ring"] for r in R]); m = np.nanmax(g, 1); lst = lambda q, f: [f(r, a) for r, a in zip(np.array(R)[q], j[q])][:14]; print(len(R), "frames %.0fs" % (time.time() - t)); print("ring as is: max %.1f, over 1: %d | moved -2..+3: max %.1f, over 1:" % (np.nanmax(g[:, 0]), (g[:, 0] > 1).sum(), np.nanmax(m)), [(r["i"], round(a), round(float(max(r["ring"])), 1)) for r, a, q in zip(R, j, m > 1) if q][:20])
    print("ridge share max %.1f %%" % (100 * max(r["ridge"][0] for r in R)), "| orange over 1 %:", [(r["i"], r["orange"]) for r in R if r["orange"] > .01][:12], "| gap min %.1f" % min(r["gap"] for r in R if r["gap"] is not None), "under 4:", [(r["i"], r["gap"]) for r in R if r["gap"] is not None and r["gap"] < 4][:14])
    f = [(r, a) for r, a in zip(R, j) if r["w"] <= 300 and r["crust"][0] is not None]
    for nm, q in (("start", lambda a: a < 84), ("end", lambda a: a > 400)):
        c = np.array([r["crust"] for r, a in f if q(a)])
        if len(c): k = np.array([r["rock"][0] for r, a in f if q(a)], float); print(nm, "far crust L %.1f..%.1f median %.1f | b %.1f..%.1f median %.1f | rock L %.1f..%.1f" % (c[:, 0].min(), c[:, 0].max(), np.median(c[:, 0]), c[:, 2].min(), c[:, 2].max(), np.median(c[:, 2]), k.min(), k.max()), "| L outside 35-43:", [(r["i"], r["crust"][0]) for r, a in f if q(a) and not 35 <= r["crust"][0] <= 43][:12], "| b outside -7..-4:", [(r["i"], r["crust"][2]) for r, a in f if q(a) and not -7 <= r["crust"][2] <= -4][:12])
