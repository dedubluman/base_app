"""outline check on graded frames: ring 1-7 px outside the shell against the surroundings 10-22 px outside: excess lightness / chroma shift towards teal. python -m shell.fringe frames"""
import sys; from shell.base import *; from shell.masks import lab, sdf
def ring(y, S):
    d = sdf(S > .5); L = lab(y); far = ((d < -10) & (d > -24)).astype(np.float32); B = blur(L * far[..., None], 8) / np.maximum(blur(far, 8), 1e-4)[..., None]; q = (d < -.5) & (d > -7) & (blur(far, 8) > .05); D = blur(L, 1.) - B; teal = q & (D[..., 0] > 8) & (D[..., 1] < -5); blue = q & (D[..., 2] < -8); return round(float(D[q][:, 0].mean()), 1), round(100 * teal.sum() / q.sum(), 1), round(100 * blue.sum() / q.sum(), 1)
if __name__ == "__main__":
    F = list(map(int, sys.argv[1].split(","))); M = np.load(WORK / "cam.npz")["M"]
    for i in F:
        S = np.load(WORK / f"grdw/{i:04d}.npy")[..., 1] / 255.; print(i, "dL ring, % teal, % blue", ring(f16(np.load(WORK / f"grd/{i:04d}.npy")), S))
        for a, k in AB.items():
            if k == i: Mc = M[i].copy(); Mc[:, 2] += Mc[:, :2] @ [.5, .5] - .5; d = np.load(WORK / f"pair_{a}.npz"); Q = (np.r_[d["M"], [[0, 0, 1]]] @ np.r_[Mc, [[0, 0, 1]]])[:2]; print("   reference itself", ring(cv2.warpAffine(d["ref"], Q, (OW, OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).clip(0, 1), S))
