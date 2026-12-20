"""Cleanup on stabilised/cropped frames: motion-compensated temporal average (+-2 frames, DIS flow gated to real motion),
mild chroma smoothing, very light luma NLM. frames_W -> frames_D (16-bit). Also prints noise metrics before/after."""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); N = 115
def load(t): return cv2.imread(str(W / f"frames_W/{t:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.   # RGB float
def gray8(x):
    y = x[..., 1] * .6 + x[..., 2] * .3 + x[..., 0] * .1
    lo, hi = np.percentile(y, [1, 99.5]); g = np.clip((y - lo) / max(hi - lo, 1e-4), 0, 1)
    return cv2.createCLAHE(2.0, (8, 8)).apply((g * 255).astype(np.uint8))
def noise_metric(x):   # std of a high-pass in a flat water patch (upper-left region, 8-bit levels), luma + chroma
    p = x[100:500, 60:460]; l = p @ np.array([.2126, .7152, .0722], np.float32)
    hp = l - cv2.GaussianBlur(l, (0, 0), 2.5); c = p[..., 2] - p[..., 1]; hc = c - cv2.GaussianBlur(c, (0, 0), 2.5)
    return float(hp.std() * 255), float(hc.std() * 255)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
F = {}
def get(t):
    if t not in F: F[t] = load(t)
    for k in [k for k in F if k < t - 3]: del F[k]
    return F[t]
(W / "frames_D").mkdir(exist_ok=True); stats = []; t0 = time.time()
_meta = json.load(open(W / "interp_meta.json")); _fj = np.array([m[1] + m[3] for m in _meta]); BETA = 0.65      # fraction of the ORIGINAL kept on the diver (less plastic skin)
def diver_prot(t):
    j = int(np.argmin(np.abs(_fj - t))); a = cv2.imread(str(W / f"masks_final/{j:04d}_d.png"), 0).astype(np.float32) / 255
    a = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))); return cv2.GaussianBlur(a, (0, 0), 6)
# noise level from consecutive-frame differences in flat water
d = [np.abs(load(t) - load(t + 1))[100:500, 60:460].mean() for t in range(10, 60, 10)]; sig = float(np.median(d)) * 1.25; print(f"[dn] temporal diff level {np.median(d)*255:.2f} lv -> sigma_t {sig*255:.2f} levels", flush=True)
sig = max(sig, 1.5 / 255)
for t in range(N):
    ref = get(t); g0 = gray8(ref); acc = ref.copy(); wsum = np.ones(ref.shape[:2], np.float32)
    for n in (t - 2, t - 1, t + 1, t + 2):
        if n < 0 or n >= N: continue
        nb = get(n); g1 = gray8(nb); fl = dis.calc(g0, g1, None)
        mag = np.hypot(fl[..., 0], fl[..., 1]); mag_s = cv2.GaussianBlur(mag, (0, 0), 4)
        gate = np.clip((mag_s - 0.5) / 1.0, 0, 1)[..., None]; fl = fl * gate        # no warping in static water
        gx, gy = np.meshgrid(np.arange(ref.shape[1], dtype=np.float32), np.arange(ref.shape[0], dtype=np.float32))
        wn = cv2.remap(nb, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.blur(np.abs(wn - ref).mean(2), (5, 5)); sc = 2.6 * sig * (1.0 if abs(n - t) == 1 else 0.8)
        w = np.exp(-(diff / sc) ** 2) * (1.0 if abs(n - t) == 1 else 0.7) * (mag_s < 12)
        acc += wn * w[..., None]; wsum += w
    out = acc / wsum[..., None]
    # chroma smoothing (YCrCb-like: keep luma, bilateral on chroma), mild
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2Lab)
    for c in (1, 2): lab[..., c] = cv2.bilateralFilter(lab[..., c].copy(), 9, 3.0, 6.0)
    out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    o16 = np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16)
    # light luma NLM on the 16-bit luma (OpenCV supports CV_16U with NORM_L1)
    if t % 1 == 0:
        ycc = cv2.cvtColor(np.clip(out, 0, 1), cv2.COLOR_RGB2YCrCb); y16 = np.clip(ycc[..., 0] * 65535, 0, 65535).astype(np.uint16)
        y16 = cv2.fastNlMeansDenoising(y16, [60.0], None, 5, 15, cv2.NORM_L1)
        ycc[..., 0] = y16.astype(np.float32) / 65535; out = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1); o16 = np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16)
    bp = (BETA * diver_prot(t))[..., None]; out = np.clip(out * (1 - bp) + ref * bp, 0, 1); o16 = np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16)   # lighter denoise on the diver
    cv2.imwrite(str(W / f"frames_D/{t:04d}.png"), o16[..., ::-1])
    if t in (20, 60, 100): stats.append((t, noise_metric(ref), noise_metric(o16.astype(np.float32) / 65535)))
    if t % 15 == 0: print(f"[dn] {t}/{N} {time.time()-t0:.0f}s", flush=True)
for t, b, a in stats: print(f"[dn] frame {t}: flat-water noise luma {b[0]:.2f}->{a[0]:.2f}  chroma {b[1]:.2f}->{a[1]:.2f} (8-bit levels)")
print("[dn] done", flush=True)
