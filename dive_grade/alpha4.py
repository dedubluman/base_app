"""Pass 4 diver alpha.  The pass-3 chain  ( guided filter r=7  ->  (g-.35)/.30  ->  ss(.40,.90) in the grade )  eroded thin structures (fingers, fin tips) and followed the
8x8 block edges of the source (stair-steps on the arm).  Here the pass-2 refined alpha (masks_final2, SAM + dark-part completion) only DEFINES the trimap; the alpha value inside a
~+-5 px unknown band comes from colour-line matting against the RESTORED frame:
   F (diver colour) / B (water colour) = normalised convolution of definite-FG / definite-BG pixels (Lab),   alpha_c = (C-B).(F-B) / |F-B|^2
   -> confidence from |F-B| -> blended with the geometric (soft) alpha -> guided filter against the frame (r 3) -> mild steepening -> 0.7 px smoothing (round contours).
Masks are warped (old frame -> new frame, DIS flow, bilinear on FLOAT alpha) only if the geometry check says the two frames are not already aligned.
usage: alpha4.py run [j0 j1] | test j | check"""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
cv2.setNumThreads(2)
W = Path("/home/user/base_app/work"); OW, OH = 1080, 1920
SRCM = W / "masks_final2"; DST = W / "masks_final4"; NEW = os.environ.get("A4_FRAMES", "frames_I2"); OLD = "frames_I"
LUM = np.array([.2126, .7152, .0722], np.float32)
P_SM = float(os.environ.get("A4_SM", "1.1")); P_GAIN = float(os.environ.get("A4_GAIN", "1.7"))


def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def nc(x, m, s): return cv2.GaussianBlur(x * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-4)
def rd(path): return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.
def rgb2lab(x): return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def align(a, old, new, box):
    """flow old -> new inside the box; returns (aligned alpha, median |flow|, p95 |flow|, warped?)"""
    x0, y0, x1, y1 = box
    g0 = np.clip((old[y0:y1, x0:x1] @ LUM) * 255 * 1.6, 0, 255).astype(np.uint8); g1 = np.clip((new[y0:y1, x0:x1] @ LUM) * 255 * 1.6, 0, 255).astype(np.uint8)
    fl = dis.calc(g1, g0, None)                           # new -> old : for every NEW pixel where to sample the OLD alpha
    mag = np.hypot(fl[..., 0], fl[..., 1]); sel = a[y0:y1, x0:x1] > 0.05
    med = float(np.median(mag[sel])) if sel.any() else 0.0; p95 = float(np.percentile(mag[sel], 95)) if sel.any() else 0.0
    if med < 0.25 and p95 < 1.0: return a, med, p95, False
    fl = cv2.GaussianBlur(fl, (0, 0), 3.0)                # smooth flow (texture differs a bit between the two renditions)
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    out = a.copy()
    out[y0:y1, x0:x1] = cv2.remap(np.ascontiguousarray(a[y0:y1, x0:x1], np.float32), np.ascontiguousarray((gx + fl[..., 0]) - x0, np.float32), np.ascontiguousarray((gy + fl[..., 1]) - y0, np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, med, p95, True


def refine(im, a_in):
    """im float RGB (restored, 0..1), a_in soft alpha 0..1 -> refined straight alpha.
    F / B colours come from PLATEAU pixels (>= 5 px inside / >= 6 px outside the contour): the source has edge ringing (water-side undershoot, skin-side overshoot, ~3-4 px wide),
    so colours taken next to the contour would be polluted; the colour-line projection of the edge pixels on the plateau F-B line gives a clean step (overshoot -> clipped to 1, undershoot -> 0)."""
    hard = (a_in > 0.5).astype(np.uint8)
    if hard.sum() < 200: return a_in
    lab = rgb2lab(im); lab[..., 0] *= 0.8
    d_in = cv2.distanceTransform(hard, cv2.DIST_L2, 3); d_out = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 3)
    FGw = np.maximum.reduce([(d_in >= 5).astype(np.float32), 0.5 * ((d_in >= 3) & (d_in < 5)), 0.25 * ((d_in >= 1.5) & (d_in < 3))]).astype(np.float32)      # thin structures (fingers, fin tips): shallower support, lower weight
    BG = ((d_out >= 6) & (a_in < 0.02)).astype(np.float32)
    Fc = np.stack([nc(lab[..., k], FGw, 6.0) for k in range(3)], -1); Bc = np.stack([nc(lab[..., k], BG, 7.0) for k in range(3)], -1)
    Fc2 = np.stack([nc(lab[..., k], FGw, 16.0) for k in range(3)], -1); Bc2 = np.stack([nc(lab[..., k], BG, 24.0) for k in range(3)], -1)
    okF = cv2.GaussianBlur(FGw, (0, 0), 6.0) > 0.02; okB = cv2.GaussianBlur(BG, (0, 0), 7.0) > 0.02
    Fc = np.where(okF[..., None], Fc, Fc2); Bc = np.where(okB[..., None], Bc, Bc2)
    FB = Fc - Bc; den = (FB ** 2).sum(-1) + 1.0; ac = np.clip(((lab - Bc) * FB).sum(-1) / den, 0, 1)
    conf = ss(10.0, 28.0, np.sqrt((FB ** 2).sum(-1)))
    U = (d_in < 5) & (d_out < 6)                                                              # unknown band: ~ 5 px inside .. 6 px outside the pass-2 contour
    a_geo = cv2.GaussianBlur(a_in, (0, 0), 1.0)
    a = np.where(U, conf * ac + (1 - conf) * a_geo, np.where(hard > 0, 1.0, 0.0)).astype(np.float32)
    g = cv2.ximgproc.guidedFilter(np.ascontiguousarray(im, np.float32), np.ascontiguousarray(a, np.float32), 1, 2e-3)       # tiny support: only removes single-pixel noise
    a = np.where(U, np.clip(g, 0, 1), a)
    # contour smoothing without widening the transition: blur (rounds the 0.5 iso-contour -> no stair-steps) then steepen around 0.5 (-> ~2-2.5 px transition, like the source edge)
    bl = cv2.GaussianBlur(a, (0, 0), P_SM); a = np.where(U, np.clip((bl - 0.5) * P_GAIN + 0.5, 0, 1), a)
    a[d_out > 8] = 0
    return a.astype(np.float32)


def run(j0=0, j1=400):
    DST.mkdir(exist_ok=True); t0 = time.time(); log = {}
    for j in range(j0, j1):
        a0 = cv2.imread(str(SRCM / f"{j:04d}_d.png"), 0).astype(np.float32) / 255.
        new = rd(W / f"{NEW}/{j:04d}.png"); ys, xs = np.nonzero(a0 > 0.03)
        if len(ys) < 100: a = a0; med = p95 = 0; wp = False
        else:
            box = (max(xs.min() - 60, 0), max(ys.min() - 60, 0), min(xs.max() + 61, OW), min(ys.max() + 61, OH))
            old = rd(W / f"{OLD}/{j:04d}.png"); a_al, med, p95, wp = align(a0, old, new, box); a = refine(new, a_al)
        cv2.imwrite(str(DST / f"{j:04d}_d.png"), np.clip(a * 65535 + .5, 0, 65535).astype(np.uint16))
        log[j] = [med, p95, bool(wp), float(a.sum()), float(a0.sum())]
        if j % 25 == 0: print(f"[a4] {j} {time.time()-t0:.0f}s  flow med/p95 {med:.2f}/{p95:.2f} warped {wp}  area {a.sum():.0f} (pass-2 {a0.sum():.0f})", flush=True)
    json.dump(log, open(W / f"alpha4_log_{j0}_{j1}.json", "w"))
    v = np.array(list(log.values())); print(f"[a4] done: warped {int(v[:,2].sum())}/{len(v)} frames; flow median of medians {np.median(v[:,0]):.2f}, max p95 {v[:,1].max():.2f}; area ratio new/pass2 median {np.median(v[:,3]/np.maximum(v[:,4],1)):.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 400)
