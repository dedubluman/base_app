"""7. luma sharpening, fine grain, dither, H.264. Adapted from eel/finish.py. python -m shell.finish"""
import subprocess, json
from multiprocessing import Pool
from shell.base import *
from shell.timemap import build as tm
DST = REPO / f"output/shell_graded_9x16{'_v' + TAG if TAG else ''}.mp4"; SIG, THR, GRAIN = .9, .002, .7; A_SHELL, A_ROCK, A_BED = .45, .22, .15
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def scale():
    """sharpening scale per output frame from the measured sharpness of its source frames (plan2)"""
    P = json.loads((WORK / "plan_look.json").read_text()) if TAG else None; return (lambda u: 1.) if P is None else (lambda u, k=np.array(sorted(map(int, P))): float(np.interp(u, k, [P[str(i)]["sharp"] for i in k])))
def picture(j, u):
    i = int(np.floor(u)); t = u - i; r = lambda k: np.load(WORK / f"grdw{TAG}/{k:04d}.npy")[..., :2].astype(np.float32) / 255; w = r(i) if t == 0 else (1 - t) * r(i) + t * r(i + 1)      # only steers sharpening strength
    return f16(np.load(WORK / (f"grd{TAG}/{i:04d}.npy" if t == 0 else f"syn{TAG}/{j:03d}.npy"))), w
def sharpen(x, w, f=1.):
    y = luma(x).astype(np.float32); m = (w[..., 1] > .5).astype(np.uint8); d = np.where(m > 0, cv2.distanceTransform(m, cv2.DIST_L2, 5), cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)); amt = A_SHELL * w[..., 1] + A_ROCK * w[..., 0] + A_BED * (1 - w[..., 0] - w[..., 1]).clip(0); amt = blur((f * amt * ss(2., 5., d)).astype(np.float32), 1.) * ss(.10, .22, blur(y, 2.))
    h = y - blur(y, SIG); h = np.sign(h) * np.maximum(np.abs(h) - THR, 0); k = np.ones((3, 3), np.uint8); s = y + amt * h; s = np.minimum(np.maximum(s, cv2.erode(y, k) - .01), cv2.dilate(y, k) + .01); return np.clip(x + (s - y)[..., None], 0, 1)
half = lambda c: cv2.sepFilter2D(c, -1, np.array([.25, .5, .25], np.float32), np.array([.5, .5], np.float32), anchor=(1, 0), borderType=cv2.BORDER_REPLICATE)[::2, ::2]      # 4:2:0, chroma sited left
def one(a):
    j, u = a; cv2.setNumThreads(1); rng = np.random.default_rng(7000 + j); x, w = picture(j, u); x = sharpen(x, w, scale()(u)); Y = luma(x).astype(np.float32); g = rng.standard_normal(Y.shape, dtype=np.float32); g = .65 * g + .7 * blur(g, .7); tp = lambda s: rng.random(s, dtype=np.float32) - rng.random(s, dtype=np.float32)
    y = 16 + 219 * Y + GRAIN * g + .5 * tp(Y.shape); o = [np.clip(np.rint(y), 16, 235).astype(np.uint8)]
    for c in (128 + 112 * (x[..., 2] - Y) / (1 - .0722), 128 + 112 * (x[..., 0] - Y) / (1 - .2126)): c = half(c.astype(np.float32)); o.append(np.clip(np.rint(c + tp(c.shape)), 16, 240).astype(np.uint8))
    return b"".join(q.tobytes() for q in o)
if __name__ == "__main__":
    DST.parent.mkdir(exist_ok=True); u = tm()[0]; tmp = WORK / "enc.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{OW}x{OH}", "-r", "30", "-color_range", "tv", "-colorspace", "bt709", "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "15", "-preset", "slow", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-r", "30", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    with Pool(3) as P:
        for b in P.imap(one, list(enumerate(u)), chunksize=2): p.stdin.write(b)
    p.stdin.close(); assert p.wait() == 0; import shutil; shutil.copy(tmp, DST); print("encoded", round(DST.stat().st_size / 1e6, 1), "MB")
