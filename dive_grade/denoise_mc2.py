"""Pass 4 / step 3 - temporal MC denoise (pass-3 algorithm, unchanged parameters) on the RESTORED + cropped frames, then a float DEBANDING of smooth gradients.
   frames_W2 -> frames_D2  (16-bit).      usage: denoise_mc2.py [t0 t1]
deband(x): the gradient steps left by 8-bit quantisation (water, skin, rays) are removed from the LOW band only (sigma 2.5 Gaussian base) by a wide-support / tiny-range
bilateral filter weighted by a flatness map; the fine detail layer (x - base) is added back untouched, so texture and noise statistics survive and real edges (range >> 2 LSB) are not touched."""
import sys, os, json, time; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
from pathlib import Path
cv2.setNumThreads(os.cpu_count())
W = Path("/home/user/base_app/work"); N = 115
LUM = np.array([.2126, .7152, .0722], np.float32)
SRC, DST = "frames_W2", "frames_D2"


def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def deband(x, rng_lsb=3.5, sig_s=8.0, ds=3, base_sig=2.5, flat0=0.25, flat1=0.9):
    """x float32 RGB 0..1.  rng_lsb: bilateral range (L1 over the 3 channels, 8-bit levels): a one-level contour step moves all 3 channels by ~1 -> L1 ~3."""
    h, w = x.shape[:2]
    base = cv2.GaussianBlur(x, (0, 0), base_sig); detail = x - base
    sm = cv2.resize(base, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    b = cv2.bilateralFilter(np.ascontiguousarray(sm, np.float32), 0, rng_lsb / 255., sig_s)
    b = cv2.bilateralFilter(b, 0, rng_lsb / 255., sig_s)                                        # two passes: wide gradient ramps
    up = cv2.resize(b, (w, h), interpolation=cv2.INTER_CUBIC)
    y = base @ LUM; gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 8. * 255; gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 8. * 255
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 5.0)                                       # regional gradient (8-bit levels / px)
    wf = (1 - ss(flat0, flat1, mag))[..., None]
    return np.clip(base + (up - base) * wf + detail, 0, 1), wf[..., 0]


def load(t): return cv2.imread(str(W / f"{SRC}/{t:04d}.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.   # RGB float
def gray8(x):
    y = x[..., 1] * .6 + x[..., 2] * .3 + x[..., 0] * .1
    lo, hi = np.percentile(y, [1, 99.5]); g = np.clip((y - lo) / max(hi - lo, 1e-4), 0, 1)
    return cv2.createCLAHE(2.0, (8, 8)).apply((g * 255).astype(np.uint8))
def noise_metric(x):   # std of a high-pass in a flat water patch (upper-left region, 8-bit levels), luma + chroma
    p = x[100:500, 60:460]; l = p @ LUM
    hp = l - cv2.GaussianBlur(l, (0, 0), 2.5); c = p[..., 2] - p[..., 1]; hc = c - cv2.GaussianBlur(c, (0, 0), 2.5)
    return float(hp.std() * 255), float(hc.std() * 255)


def main(t0=0, t1=N):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); F = {}
    def get(t):
        if t not in F: F[t] = load(t)
        for k in [k for k in F if k < t - 3]: del F[k]
        return F[t]
    (W / DST).mkdir(exist_ok=True); stats = []; tt = time.time()
    _meta = json.load(open(W / "interp_meta.json")); _fj = np.array([m[1] + m[3] for m in _meta]); BETA = 0.65      # fraction of the ORIGINAL kept on the diver (less plastic skin)
    def diver_prot(t):
        j = int(np.argmin(np.abs(_fj - t))); a = cv2.imread(str(W / f"masks_final/{j:04d}_d.png"), 0).astype(np.float32) / 255
        a = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))); return cv2.GaussianBlur(a, (0, 0), 6)
    d = [np.abs(load(t) - load(t + 1))[100:500, 60:460].mean() for t in range(10, 60, 10)]; sig = float(np.median(d)) * 1.25
    print(f"[dn2] temporal diff level {np.median(d)*255:.2f} lv -> sigma_t {sig*255:.2f} levels (floor 1.5)", flush=True)
    sig = max(sig, 1.5 / 255)
    for t in range(t0, t1):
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
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2Lab)                                       # chroma smoothing (keep luma), mild
        for c in (1, 2): lab[..., c] = cv2.bilateralFilter(lab[..., c].copy(), 9, 3.0, 6.0)
        out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        ycc = cv2.cvtColor(np.clip(out, 0, 1), cv2.COLOR_RGB2YCrCb); y16 = np.clip(ycc[..., 0] * 65535, 0, 65535).astype(np.uint16)     # light luma NLM (16-bit)
        y16 = cv2.fastNlMeansDenoising(y16, [60.0], None, 5, 15, cv2.NORM_L1)
        ycc[..., 0] = y16.astype(np.float32) / 65535; out = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)
        bp = (BETA * diver_prot(t))[..., None]; out = np.clip(out * (1 - bp) + ref * bp, 0, 1)                                          # lighter denoise on the diver
        out, wf = deband(out)                                                                                                         # float deband (after all smoothing)
        o16 = np.clip(out * 65535 + .5, 0, 65535).astype(np.uint16); cv2.imwrite(str(W / f"{DST}/{t:04d}.png"), o16[..., ::-1])
        if t in (20, 60, 100): stats.append((t, noise_metric(ref), noise_metric(o16.astype(np.float32) / 65535), float(wf.mean())))
        if t % 5 == 0: print(f"[dn2] {t}/{N} {time.time()-tt:.0f}s", flush=True)
    for t, b, a, f in stats: print(f"[dn2] frame {t}: flat-water noise luma {b[0]:.2f}->{a[0]:.2f}  chroma {b[1]:.2f}->{a[1]:.2f} (8-bit levels); deband flat-weight mean {f:.2f}")
    print("[dn2] done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else N)
