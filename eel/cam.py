"""5. rock motion of all source frames + virtual camera (stabilisation, reframing and 9:16 in one resampling) -> work/cam.npz    python -m eel.cam"""
from .base import *
from .masks import mask, bbox


def boxes(pre=False):
    """box of every source frame: interpolated between the masked pictures, then a 9-frame median"""
    if pre: from .sam_eel import boxes as pb; q = pb(); U = sorted(q); b = np.array([q[n] for n in U])
    else: U = used(); b = np.array([bbox(mask(n)) for n in U])
    a = np.stack([np.interp(np.arange(NSRC), U, b[:, k]) for k in range(4)], 1); p = np.pad(a, ((4, 4), (0, 0)), mode="edge"); return np.median(np.stack([p[i:i + NSRC] for i in range(9)]), 0)
def cam(): z = np.load(WORK / "cam.npz"); return {i: m for i, m in enumerate(z["M"])}


if __name__ == "__main__":
    P = np.load(WORK / "proxy.npy"); g = [cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in P]; B = boxes("pre" in sys.argv); D = M.track(lambda i: g[i], B); x, fr = ramp(); C = M.camera(D, B, x, width=WIDTH); np.savez(WORK / "cam.npz", M=np.stack([C[i] for i in range(NSRC)]), D=D, B=B)
    U = used(); s = np.array([np.hypot(C[n][0, 0], C[n][1, 0]) for n in U]); inv = {n: np.linalg.inv(np.vstack([C[n], [0, 0, 1]])) for n in U}; bb = np.array([(lambda q: [*q[0], *q[1]])((np.array([[*B[n][:2], 1], [*B[n][2:], 1]]) @ inv[n].T)[:, :2]) for n in U]); cx, cy, w = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2, (bb[:, 2] - bb[:, 0]) / OW
    co = np.array([C[n] @ np.array([[0, 0, 1], [OW - 1, 0, 1], [0, OH - 1, 1], [OW - 1, OH - 1, 1.]]).T for n in U]); print("crop width %.0f..%.0f source px; corners x %.1f..%.1f y %.1f..%.1f" % (s.min() * OW, s.max() * OW, co[:, 0].min(), co[:, 0].max(), co[:, 1].min(), co[:, 1].max()))
    CLIP == 1 and print("eel centre x %.0f..%.0f y %.0f..%.0f; width at start %.1f %%, median t 18.6-21.1 %.1f %%, max %.1f %%" % (cx.min(), cx.max(), cy.min(), cy.max(), 100 * w[0], 100 * np.median([q for q, n in zip(w, U) if 18.6 < n / FPS < 21.1]), 100 * w.max())); print("top right corner of picture A in photo px (736 wide): x %.0f y %.0f" % tuple((C[0] @ [OW - 1, 0, 1]) / W * 736))
