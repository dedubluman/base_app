"""8. luma sharpening (eel and lit rock; none within 4 px of the outline, none in the shadows), fine grain, dither, H.264. As pipeline/finish916.py.   python -m eel.finish"""
import subprocess
from multiprocessing import Pool
from .base import *
DST = REPO / "output" / "moray_graded_9x16.mp4"; AMOUNT, SIG, THR, GRAIN = .6, .9, .003, .8
rd = lambda p: cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


def frame(j, fr, ext=""):
    """path of output frame j (picture, or its _a / _e mask)"""
    return (GRD / f"{fr[j][1]:04d}{ext}.png") if fr[j][0] == "real" else (OUT / f"{j:04d}{ext}.png")
def sharp_mask(x, a):
    """1 on the eel and on lit rock (L > 12), 0 in the shadows and within 4 px of the outline"""
    L = M.blur(M.lab(x)[..., 0], 2.); m = (a > .5).astype(np.uint8); d = np.where(m > 0, cv2.distanceTransform(m, cv2.DIST_L2, 5), cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)); return M.blur(np.maximum(m * M.ss(4, 9, L), M.ss(12, 16, L)), 1.) * M.ss(4.5, 7., d)
def sharpen(x, m):
    y = luma(x).astype(np.float32); d = y - cv2.GaussianBlur(y, (0, 0), SIG); d = np.sign(d) * np.maximum(np.abs(d) - THR, 0); k = np.ones((3, 3), np.uint8); s = y + AMOUNT * d * m; s = np.minimum(np.maximum(s, cv2.erode(y, k) - .012), cv2.dilate(y, k) + .012); return np.clip(x + (s - y)[..., None], 0, 1)
half = lambda c: cv2.sepFilter2D(c, -1, np.array([.25, .5, .25], np.float32), np.array([.5, .5], np.float32), anchor=(1, 0), borderType=cv2.BORDER_REPLICATE)[::2, ::2]      # 4:2:0, chroma sited left
def eye_chroma(p, c, e, it=6):
    """4:2:0 halves the colour resolution and takes 3 a* off the thin red ring of the eye. Inside the eye the small chroma plane c is corrected until the player's interpolation gives back
    the graded chroma p; nothing outside the eye changes"""
    ys, xs = np.nonzero(e > .02)
    if not len(ys): return c
    y0, y1, x0, x1 = max(ys.min() // 2 * 2 - 16, 0), min(ys.max() // 2 * 2 + 18, OH), max(xs.min() // 2 * 2 - 16, 0), min(xs.max() // 2 * 2 + 18, OW); P, E = p[y0:y1, x0:x1], e[y0:y1, x0:x1]; q = c[y0 // 2:y1 // 2, x0 // 2:x1 // 2].copy(); w = half(E); up = np.array([[.5, 0, 0], [0, .5, -.25]])
    for _ in range(it): q += w * half(E * (P - cv2.warpAffine(q, up, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)))
    c = c.copy(); c[y0 // 2:y1 // 2, x0 // 2:x1 // 2] = q; return c
FR = None
def one(j):
    global FR
    if FR is None: FR = ramp()[1]; cv2.setNumThreads(1)
    rng = np.random.default_rng(7000 + j); x = load16(frame(j, FR)); a = rd(frame(j, FR, "_a")).astype(np.float32) / 65535; x = sharpen(x, sharp_mask(x, a)); Y = luma(x).astype(np.float32)
    g = rng.standard_normal(Y.shape, dtype=np.float32); g = .65 * g + .7 * cv2.GaussianBlur(g, (0, 0), .7); tp = lambda s: rng.random(s, dtype=np.float32) - rng.random(s, dtype=np.float32)
    y = 16 + 219 * Y + GRAIN * g + .5 * tp(Y.shape); cb = 128 + 224 * .5 * (x[..., 2] - Y) / (1 - .0722); cr = 128 + 224 * .5 * (x[..., 0] - Y) / (1 - .2126); o = [np.clip(np.rint(y), 16, 235).astype(np.uint8)]
    e = rd(frame(j, FR, "_e")).astype(np.float32) / 255
    for c in (cb, cr): c = eye_chroma(c.astype(np.float32), half(c.astype(np.float32)), e); o.append(np.clip(np.rint(c + tp(c.shape)), 16, 240).astype(np.uint8))
    return b"".join(q.tobytes() for q in o)


if __name__ == "__main__":
    DST.parent.mkdir(exist_ok=True); n = len(ramp()[1]); tmp = DST.with_name("tmp_moray.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{OW}x{OH}", "-r", "30", "-color_range", "tv", "-colorspace", "bt709", "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "slow", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-r", "30", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    with Pool(4) as P:
        for j, b in enumerate(P.imap(one, range(n), chunksize=2)): p.stdin.write(b)
    p.stdin.close(); r = p.wait(); assert r == 0, r; tmp.rename(DST); print("encoded", DST, round(DST.stat().st_size / 1e6, 1), "MB")
