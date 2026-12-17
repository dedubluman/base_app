"""RIFE artifact check for the slow-motion section (finger morphing, particle smearing).
  loo   : leave-one-out ground truth. For source frame i, RIFE(F[i-1], F[i+1], 0.5) is compared with the REAL F[i]
          (twice the motion of an actual slow-mo pair, so it is a conservative test).  Metrics, all on graded 1080x1920 crops:
            band  = diver alpha edge band (hands / fingers / face rim), SSIM and MAE of RIFE vs truth, and of a plain blend vs truth
            specks= white top-hat particles of the truth: recall of their energy in the RIFE frame, and ghost energy elsewhere
  direct: the synthesised slow-mo frames actually written to work/rife16: particle count / peak-contrast ratio against the two
          source frames (smearing lowers the peak, ghosting raises the count).
    python -m pipeline.rife_check --loo 100-134 --out work/rife_loo.json
    python -m pipeline.rife_check --direct --out work/rife_direct.json"""
import argparse, json, sys
import numpy as np, cv2, torch
from .common import *
from . import camera as CM

CROPS = WORK / "crops16"; RIFE16 = WORK / "rife16"
K13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def crop_alpha(i, cam):
    a = cv2.imread(str(WORK / "masks_mat" / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    a3 = np.repeat(a[..., None], 3, 2)
    return CM.render_crop(a3, np.array(cam["M"][i]))[..., 0]


def edge_band(alpha, k=21):
    m = (alpha > 0.5).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return (cv2.dilate(m, ker) - cv2.erode(m, ker)) > 0


def ssim_map(a, b):
    mu_a, mu_b = cv2.blur(a, (7, 7)), cv2.blur(b, (7, 7))
    va, vb = cv2.blur(a * a, (7, 7)) - mu_a ** 2, cv2.blur(b * b, (7, 7)) - mu_b ** 2
    cab = cv2.blur(a * b, (7, 7)) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + C1) * (2 * cab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))


def tophat(y):
    return cv2.morphologyEx(y, cv2.MORPH_TOPHAT, K13)


def speck_stats(y):
    th = tophat(y)
    m = th > 0.03
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    big = int((st[1:, cv2.CC_STAT_AREA] >= 4).sum()) if n > 1 else 0
    return th, big


def loo_one(net, i, cam):
    f0, f1, T = (load16(CROPS / f"{j:04d}.png") for j in (i - 1, i + 1, i))
    R = net.interp(f0, f1, 0.5); B = 0.5 * (f0 + f1)
    yT, yR, yB = luma(T), luma(R), luma(B)
    band = edge_band(crop_alpha(i, cam))
    out = dict(frame=i, band_px=int(band.sum()))
    for n, y in (("R", yR), ("B", yB)):
        s = ssim_map(y, yT)
        out["ssim_band_" + n] = float(s[band].mean()); out["mae_band_" + n] = float(np.abs(y - yT)[band].mean())
    thT, thR, thB = tophat(yT), tophat(yR), tophat(yB)
    sp = cv2.dilate((thT > 0.03).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    tot = float(thT[sp].sum()) + 1e-9
    out["speck_recall_R"] = float(np.minimum(thR, thT)[sp].sum() / tot); out["speck_recall_B"] = float(np.minimum(thB, thT)[sp].sum() / tot)
    spw = cv2.dilate((thT > 0.03).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    out["speck_ghost_R"] = float(thR[~spw & (thR > 0.03)].sum() / (thR[thR > 0.03].sum() + 1e-9))
    out["speck_ghost_T"] = float(thT[~spw & (thT > 0.03)].sum() / (thT[thT > 0.03].sum() + 1e-9))
    return out


def direct(cam, u):
    res = {}
    for k, uk in enumerate(u):
        i0 = int(np.floor(uk)); t = float(uk - i0)
        if i0 >= N_FRAMES - 1:
            i0, t = N_FRAMES - 2, 1.0
        if not (0.04 <= t <= 0.96):
            continue
        yF = luma(load16(RIFE16 / f"{k:04d}.png"))
        yA, yB = luma(load16(CROPS / f"{i0:04d}.png")), luma(load16(CROPS / f"{i0+1:04d}.png"))
        (tF, nF), (tA, nA), (tB, nB) = speck_stats(yF), speck_stats(yA), speck_stats(yB)
        pk = lambda th: float(np.percentile(th, 99.7))
        res[k] = dict(pair=i0, t=round(t, 3), count_ratio=nF / max(0.5 * (nA + nB), 1), peak_ratio=pk(tF) / max(0.5 * (pk(tA) + pk(tB)), 1e-6))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--loo", default=None); ap.add_argument("--direct", action="store_true"); ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=None, help="comma list for --loo (overrides range)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    cam = json.loads((WORK / "camera.json").read_text())
    if a.loo or a.frames:
        from .rife import RIFE
        net = RIFE()
        fr = [int(x) for x in a.frames.split(",")] if a.frames else list(range(*[int(v) for v in a.loo.split("-")]))
        res = []
        for i in fr:
            res.append(loo_one(net, i, cam)); print(i, {k: round(v, 3) for k, v in res[-1].items() if k.startswith(("ssim", "speck_rec"))}, flush=True)
        json.dump(res, open(a.out, "w"))
    if a.direct:
        u = np.array(json.loads((WORK / "ramp.json").read_text())["u"])
        res = direct(cam, u); json.dump(res, open(a.out, "w")); print("direct frames", len(res))
