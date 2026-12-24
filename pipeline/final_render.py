"""Speed ramp + RIFE (on the final 1080x1920 graded crops) -> luminance sharpen -> dither -> x264 encode."""
import sys, json, time, subprocess, argparse
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2, torch
from pipeline.common import *
from pipeline import ramp as RP

OUT = REPO / "output" / "GX01262_graded_vertical.mp4"
W, H = 1080, 1920
CROPS16 = WORK / "crops16"
RIFE16 = WORK / "rife16"


# ---------------------------------------------------------------- sharpen (luma only, thresholded, halo-guarded)
def sharpen(rgb, sigma=0.8, amount=0.7, thr=0.0035):
    y = luma(rgb).astype(np.float32)
    b = cv2.GaussianBlur(y, (0, 0), sigma)
    d = y - b
    dc = np.sign(d) * np.maximum(np.abs(d) - thr, 0)                # coring: noise / gradients / particles untouched
    sp = cv2.dilate(speck_mask(rgb, 0.03, 2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    w = 1 - 0.85 * cv2.GaussianBlur(sp, (0, 0), 1.5)
    ys = y + amount * dc * w
    k = np.ones((3, 3), np.uint8)
    lo, hi = cv2.erode(y, k) - 0.002, cv2.dilate(y, k) + 0.002          # no overshoot past the local range -> no halos
    ys = np.minimum(np.maximum(ys, lo), hi)
    return np.clip(rgb + (ys - y)[..., None], 0, 1)


# ---------------------------------------------------------------- dither + RGB -> yuv420p (BT.709 limited)
_rng = np.random.default_rng(1234)


def to_yuv420_dithered(rgb):
    Yf = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    Cb = 0.5 * (rgb[..., 2] - Yf) / (1 - 0.0722)
    Cr = 0.5 * (rgb[..., 0] - Yf) / (1 - 0.2126)
    y = 16 + 219 * Yf
    g = _rng.standard_normal(Yf.shape).astype(np.float32)
    g = 0.65 * g + 0.35 * cv2.GaussianBlur(g, (0, 0), 0.7) * 2.0           # fine-grain texture, slightly correlated
    tpdf = (_rng.random(Yf.shape, dtype=np.float32) - _rng.random(Yf.shape, dtype=np.float32))
    y = y + 0.55 * g + 0.5 * tpdf                                            # ~ +-1 LSB dither + subtle grain (8-bit steps)
    cb = cv2.resize(128 + 224 * Cb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cr = cv2.resize(128 + 224 * Cr, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    n = lambda a: a + 0.5 * _rng.standard_normal(a.shape).astype(np.float32) + 0.4 * (_rng.random(a.shape, dtype=np.float32) - _rng.random(a.shape, dtype=np.float32))
    to8 = lambda a, lo, hi: np.clip(np.rint(a), lo, hi).astype(np.uint8)
    return to8(y, 16, 235), to8(n(cb), 16, 240), to8(n(cr), 16, 240)


def rife_metric(f0, f1, m):
    """Proxy for morphing/warping: (a) luma of the synthesised frame outside the local [min,max] of both sources (25 px window)
    on edge pixels, normalised by edge contrast; (b) edge high-pass energy vs the mean of the sources."""
    y0, y1, ym = luma(f0), luma(f1), luma(m)
    k = np.ones((25, 25), np.uint8)
    lo = np.minimum(cv2.erode(y0, k), cv2.erode(y1, k)); hi = np.maximum(cv2.dilate(y0, k), cv2.dilate(y1, k))
    viol = np.maximum(lo - ym, 0) + np.maximum(ym - hi, 0)
    ym2 = cv2.GaussianBlur(0.5 * (y0 + y1), (0, 0), 1.0)
    g = np.hypot(cv2.Sobel(ym2, cv2.CV_32F, 1, 0), cv2.Sobel(ym2, cv2.CV_32F, 0, 1))
    edge = g > np.percentile(g, 96)
    v = float(viol[edge].mean() / (g[edge].mean() + 1e-6))
    hp = lambda y: (y - cv2.GaussianBlur(y, (0, 0), 1.5))[edge].std()
    hpr = float(hp(ym) / (0.5 * (hp(y0) + hp(y1)) + 1e-9))
    return v, hpr


def load_crop(i):
    return load16(CROPS16 / f"{i:04d}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", type=int, default=None)
    ap.add_argument("--v-slow", type=float, default=0.4)
    ap.add_argument("--hold", type=float, default=1.7)
    ap.add_argument("--stage", default="all", choices=["rife", "encode", "all"])
    ap.add_argument("--floor", default=None, help="json {pair: min speed}")
    a = ap.parse_args()
    cam = json.loads((WORK / "camera.json").read_text())
    hero = a.hero if a.hero is not None else cam["hero"]
    floor = {int(k): v for k, v in json.loads(a.floor).items()} if a.floor else None
    u, tk, info = RP.build(hero, N_FRAMES, v_slow=a.v_slow, hold=a.hold, pair_floor=floor)
    print("ramp:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}, "| output frames", len(u), "duration %.2fs" % (len(u) / 30), flush=True)
    json.dump(dict(u=u.tolist(), info=info), open(WORK / "ramp.json", "w"))
    RIFE16.mkdir(exist_ok=True)
    if a.stage in ("rife", "all"):
        from pipeline.rife import RIFE
        torch.set_num_threads(4)
        net = RIFE()
        cache = {}; qc = {}
        t0 = time.time()
        for k, uk in enumerate(u):
            outp = RIFE16 / f"{k:04d}.png"
            if outp.exists():
                continue
            i0 = int(np.floor(uk)); t = float(uk - i0)
            if i0 >= N_FRAMES - 1:
                i0, t = N_FRAMES - 2, 1.0
            for j in (i0, i0 + 1):
                if j not in cache:
                    cache[j] = load_crop(j)
            for j in list(cache):
                if j < i0 - 1:
                    del cache[j]
            if t < 0.04:
                fr = cache[i0]
            elif t > 0.96:
                fr = cache[i0 + 1]
            else:
                fr = net.interp(cache[i0], cache[i0 + 1], t)
                qc[k] = dict(pair=i0, t=round(t, 3), **dict(zip(("viol", "hp_ratio"), rife_metric(cache[i0], cache[i0 + 1], fr))))
            save16(outp, fr)
            if k % 20 == 0:
                print("rife", k, f"{time.time()-t0:.0f}s", flush=True)
        qp = WORK / "rife_qc.json"
        old = json.loads(qp.read_text()) if qp.exists() else {}
        old.update({str(k): v for k, v in qc.items()}); qp.write_text(json.dumps(old))
    if a.stage in ("encode", "all"):
        OUT.parent.mkdir(exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
               "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
               "-x264-params", "aq-mode=3", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-movflags", "+faststart", str(OUT)]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for k in range(len(u)):
            fr = sharpen(load16(RIFE16 / f"{k:04d}.png"))
            y, cb, cr = to_yuv420_dithered(fr)
            pr.stdin.write(y.tobytes()); pr.stdin.write(cb.tobytes()); pr.stdin.write(cr.tobytes())
            if k % 40 == 0:
                print("encode", k, f"{time.time()-t0:.0f}s", flush=True)
        pr.stdin.close(); pr.wait()
        print("encoded ->", OUT, "rc", pr.returncode)


if __name__ == "__main__":
    main()
