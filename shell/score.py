"""A and B against the references in reference geometry: mean dE2000 after a 4 px blur, detail bands. compare({'A': rgb 1080x1920, ...})"""
from shell.base import *
from shell.fit import full_weights, er
from shell import cam as CM
from skimage.color import rgb2lab, deltaE_ciede2000 as dE
FW = {}
def compare(im, bands=False, verbose=True, cam="cam.npz"):
    out = {}; M = np.load(WORK / cam)["M"]
    for a, y in im.items():
        if a not in FW: FW[a] = full_weights(a)
        raw, ref, S, R, Z = FW[a]; h, w = S.shape; T = np.load(WORK / f"pair_{a}.npz")["M"]; Ti = np.linalg.inv(np.r_[T, [[0, 0, 1]]]); Mc = M[AB[a]].copy(); Mc[:, 2] += Mc[:, :2] @ [.5, .5] - .5; Q = np.linalg.inv(np.r_[Mc, [[0, 0, 1]]]) @ Ti      # ref px -> output px
        k = REFSCALE = 1 / np.hypot(*(Mc[:, 0])) * 3.623; lp = blur(y.astype(np.float32), .4 * k); x = cv2.warpAffine(lp, Q[:2], (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1)); ok = (x[..., 0] > -.5).astype(np.float32); ok[:3] = ok[-4:] = 0; ok[:, :3] = ok[:, -4:] = 0; ok = cv2.erode(ok, np.ones((3, 3), np.uint8)); x = np.where(ok[..., None] > 0, x, ref).clip(0, 1)
        nb = lambda v: blur(v * ok[..., None], 4) / np.maximum(blur(ok, 4), 1e-3)[..., None]; e = dE(rgb2lab(nb(x)), rgb2lab(nb(ref))); q = ok > 0; rg = dict(bed=(1 - S - R > .5) & q, rock=(R > .5) & q, bowl=(Z["bowl"] > .5) & q, rest=(S > .5) & (Z["bowl"] <= .5) & q); r = {k_: round(float(e[v].mean()), 2) for k_, v in rg.items()}
        if bands:
            Lx, Lr = [cv2.cvtColor(v.astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0] for v in (x, ref)]; rg["shell"] = er(S, 2) * q > 0
            for n in ("bed", "rock", "shell"): m = er(rg[n].astype(np.float32), 4 if n != "shell" else 0) > 0; r["band_" + n] = [round(float(np.std((blur(Lx, a_) - blur(Lx, b_))[m]) / np.std((blur(Lr, a_) - blur(Lr, b_))[m])), 3) for a_, b_ in ((.6, 2), (2, 6), (6, 18))]
        out[a] = r
        if verbose: print(a, r)
    return out
