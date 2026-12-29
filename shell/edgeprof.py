"""outline halo (mean L 1-3.5 px outside minus 8-14 px outside) and hardness of the amber border (steepest b step per px at the bowl's border). python -m shell.edgeprof frames"""
import sys; from shell.base import *; from shell.masks import lab, sdf
def prof(i):
    A = lab(f16(np.load(WORK / f"grd/{i:04d}.npy"))); L = A[..., 0]; S = np.load(WORK / f"grdw/{i:04d}.npy")[..., 1] > 127; d = sdf(S); m = lambda a, b: float(L[(d <= -a) & (d > -b)].mean()); ys, xs = np.nonzero(S); s = np.s_[ys.min():ys.max(), xs.min():xs.max()]; b = blur(A[..., 2], 1.)[s]; g = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1) / 8); q = S[s]; return round(m(1, 3.5) - m(8, 14), 1), [round(m(a, a + 1.01)) for a in (1, 2, 3, 5, 8, 12)], round(float(np.percentile(g[q], 97)), 2), round(float(np.percentile(np.hypot(cv2.Sobel(blur(L, 1.)[s], cv2.CV_32F, 1, 0) / 8, cv2.Sobel(blur(L, 1.)[s], cv2.CV_32F, 0, 1) / 8)[q], 97)), 2)
if __name__ == "__main__":
    for i in map(int, sys.argv[1].split(",")): print(i, "halo dL %s profile %s amber edge %s L edge %s" % prof(i))
