"""share of amber pixels on the tip side of the bowl's neck in the graded frames (ridge, aperture and crust must stay cool). python -m shell.amber -> work/amber.json"""
import sys, json
from multiprocessing import Pool
from shell.base import *
from shell import cam as CM
from shell.masks import load, lab
from shell.neck import coord
def one(i):
    cv2.setNumThreads(1); o = load(i); T, sh, D = coord(o); X0, Y0, w, h = [int(v) for v in o["win"]]; t = np.full((CH, CW), -9., np.float32); t[Y0:Y0 + h, X0:X0 + w] = cv2.resize(T.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    M = np.load(WORK / "cam.npz")["M"][i]; t = CM.warp(t, M, origin(i), cv2.INTER_LINEAR); S = np.load(WORK / f"grdw/{i:04d}.npy")[..., 1] > 200; q = S & (t > .61) & (t < 1.1); A = lab(blur(f16(np.load(WORK / f"grd/{i:04d}.npy")), 1.)); m = (A[..., 2] > 16) & (A[..., 0] > 45); return int(i), round(float(m[q].mean()), 3) if q.sum() > 50 else 0.
if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as P: R = P.map(one, used(), chunksize=8)
    v = np.array([r[1] for r in R]); (WORK / "amber.json").write_text(json.dumps(R)); print("amber share beyond the neck: median %.3f p95 %.3f max %.3f" % (np.median(v), np.percentile(v, 95), v.max()), "frames over 8 %:", [r for r in R if r[1] > .08], "at A,B", [r for r in R if r[0] in AB.values()])
