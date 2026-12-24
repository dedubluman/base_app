"""Rendered pictures A, B, C against the graded photos, through the camera crop (dE00 after the same 3-4 photo-px smoothing as fit_looks), and the leak test on graded pictures.
python -m eel.refcheck [frames | all]"""
import sys
from multiprocessing import Pool
from skimage.color import deltaE_ciede2000 as dE
from .base import *
from .cam import cam
from .accept import big


def leaks(n):
    cv2.setNumThreads(1); x = M.lab(load16(GRD / f"{n:04d}.png")); a = cv2.imread(str(GRD / f"{n:04d}_a.png"), -1).astype(np.float32) / 65535; far = cv2.dilate((a > .02).astype(np.uint8), M.ELL(3)) == 0; e = cv2.imread(str(GRD / f"{n:04d}_e.png"), 0) > 150
    k, l, s, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8)); q = l == 1 + s[1:, 4].argmax(); lit = q & (x[..., 0] > 12); return n, big(far & (x[..., 2] < -10) & (x[..., 1] > -4)), big(far & (x[..., 1] > 6)), float(np.median(x[..., 1][lit])) if lit.any() else -1, float(np.percentile(x[..., 0][q], 5))


if __name__ == "__main__":
    C = cam()
    for k, n in (() if "leaks" in sys.argv else ANCHOR.items()):
        if not (GRD / f"{n:04d}.png").exists(): continue
        o = M.lab(load16(GRD / f"{n:04d}.png")); a = cv2.imread(str(GRD / f"{n:04d}_a.png"), -1).astype(np.float32) / 65535; e = cv2.imread(str(GRD / f"{n:04d}_e.png"), 0) / 255.; T = np.array([[736 / W, 0, (736 / W - 1) / 2], [0, 1308 / H, (1308 / H - 1) / 2], [0, 0, 1]]) @ np.vstack([C[n], [0, 0, 1]]); r = M.lab(cv2.warpAffine(photo(REPO / f"refs/graded_{k}.jpg"), T[:2], (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        s = 1.9; rock = (cv2.dilate((a > .02).astype(np.uint8), M.ELL(8)) == 0).astype(np.float32); inn = (cv2.erode((a > .97).astype(np.uint8), M.ELL(2)) > 0) & (cv2.dilate((e > .05).astype(np.uint8), M.ELL(3)) == 0)
        if k == "C": z = np.zeros((1308, 736), np.uint8); cv2.fillPoly(z, [M.TEETH], 1); inn &= cv2.warpAffine(z, T[:2], (OW, OH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) == 0
        w = inn.astype(np.float32); d = [dE(M.mb(o, m, q * s)[m > .99].astype(float), M.mb(r, m, q * s)[m > .99].astype(float)).mean() for m, q in ((rock, 4), (w, 3))]; ring = lambda x: np.median(x[..., 1][(e > .9) & (x[..., 0] > 12)]); print(f"{k}: rocks dE00 {d[0]:.2f}  eel dE00 {d[1]:.2f}  | mean L a b rock {np.round(o[rock > 0].mean(0), 1)} photo {np.round(r[rock > 0].mean(0), 1)} | eel {np.round(o[inn].mean(0), 1)} photo {np.round(r[inn].mean(0), 1)} | eye ring a* {ring(o):.0f} photo {ring(r):.0f}")
    N = sorted(int(p.stem) for p in GRD.glob("[0-9]*.png") if "_" not in p.stem)
    with Pool(2) as P: R = P.map(leaks, N)
    print(len(N), "pictures, blue leaks", [(r[0], r[1]) for r in R if r[1][0]], "red leaks", [(r[0], r[2]) for r in R if r[2][0]], "largest sub-threshold piece", max(max(r[1][1], r[2][1]) for r in R)); print("eye ring a* / pupil L:", [(r[0], round(r[0] / FPS, 1), round(r[3], 1), round(r[4], 1)) for r in R][::max(len(R) // 14, 1)], "pupil max %.2f" % max(r[4] for r in R))
