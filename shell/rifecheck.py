"""rebuild real frames from their neighbours (gap 2 = worst case, twice the real gap), align the shell (affine ECC), then compare the outline; doubling = extra edge energy next to the outline. python -m shell.rifecheck k n frames"""
import sys, torch
from shell.interp import *; from shell.rife import RIFE; from shell.masks import sdf
if __name__ == "__main__":
    torch.set_num_threads(2); cv2.setNumThreads(1); torch.set_flush_denormal(True); R = RIFE()
    for i in [int(v) for v in sys.argv[3].split(",")][int(sys.argv[1])::int(sys.argv[2])]:
        a, b, c = real(i - 1), real(i + 1), real(i); x = match_detail(R.interp(a, b, .5), a, b, .5); w = np.load(WORK / f"grdw/{i:04d}.npy")[..., 1]; d = sdf(w > 127); ys, xs = np.nonzero(d > -40); s = np.s_[ys.min():ys.max(), xs.min():xs.max()]; e = np.abs(d[s]) < 7; g = lambda v: luma(v)[s].astype(np.float32)
        def al(v): 
            M = np.eye(2, 3, dtype=np.float32); _, M = cv2.findTransformECC(blur(g(c), 1.5), blur(g(v), 1.5), M, cv2.MOTION_AFFINE, (3, 80, 1e-6), (d[s] > -25).astype(np.uint8), 1); return cv2.warpAffine(g(v), M, g(v).shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), M
        (xa, M), (ra, _) = al(x), al(a); G_ = lambda v: np.hypot(cv2.Sobel(blur(v, 1.), cv2.CV_32F, 1, 0), cv2.Sobel(blur(v, 1.), cv2.CV_32F, 0, 1)); cy, cx = (d[s].shape[0] / 2, d[s].shape[1] / 2); sh = M @ [cx, cy, 1] - [cx, cy]
        print(i, "offset of the real middle px", np.round(sh, 1), "| outline MAE aligned: RIFE", round(float(np.abs(xa - g(c))[e].mean()) * 255, 2), " real neighbour", round(float(np.abs(ra - g(c))[e].mean()) * 255, 2), "| edge energy RIFE/real", round(float(G_(xa)[e].mean() / G_(g(c))[e].mean()), 3), flush=True)
