"""Acceptance, measured on the decoded MP4. python -m eel.accept"""
import json, subprocess
from multiprocessing import Pool
from .base import *
from .finish import DST, frame, rd
YUV = WORK / "check.yuv"; FO = OW * OH * 3 // 2


def pic(j):
    a = np.memmap(YUV, np.uint8, "r", offset=j * FO, shape=(FO,)); Y = np.array(a[:OW * OH]).reshape(OH, OW).astype(np.float32); T = np.array([[.5, 0, 0], [0, .5, -.25]]); c = [cv2.warpAffine(np.array(a[OW * OH + k * (OW * OH // 4):OW * OH + (k + 1) * (OW * OH // 4)]).reshape(OH // 2, OW // 2).astype(np.float32), T, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for k in (0, 1)]
    y, u, v = (Y - 16) / 219, (c[0] - 128) / 224, (c[1] - 128) / 224; return np.clip(np.stack([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u], -1), 0, 1).astype(np.float32)
def big(z, k=20): n, l, s, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8)); return int((s[1:, 4] >= k).sum()) if n > 1 else 0, int(s[1:, 4].max()) if n > 1 else 0
FR = None
def one(j):
    global FR
    if FR is None: FR = ramp()[1]; cv2.setNumThreads(1)
    from .eyes import load; from .cam import cam
    x = M.lab(pic(j)); a = rd(frame(j, FR, "_a")).astype(np.float32) / 65535; e = rd(frame(j, FR, "_e")).astype(np.float32) / 255; far = cv2.dilate((a > .02).astype(np.uint8), M.ELL(3)) == 0; L, A, B = x[..., 0], x[..., 1], x[..., 2]; blue, red = big(far & (B < -10) & (A > -4)), big(far & (A > 6)); inn = a > .97; rock = cv2.dilate((a > .02).astype(np.uint8), M.ELL(20)) == 0
    o = dict(j=j, blue=blue, red=red, eel=[float(q[inn & (e < .02)].mean()) for q in (L, A, B)], rock=[float(q[rock].mean()) for q in (L, A, B)])
    k, l, s, c = cv2.connectedComponentsWithStats((e > .6).astype(np.uint8))
    if k > 1:
        q = l == 1 + s[1:, 4].argmax(); lit = q & (L > 12); o.update(eye_a=float(np.median(A[lit])) if lit.any() else None, eye_n=int(q.sum()), pupil=float(np.percentile(L[q], 5)), eye_c=c[1 + s[1:, 4].argmax()].tolist()); near = cv2.dilate(q.astype(np.uint8), M.ELL(25)) > 0; r = near & (A > 14) & (L > 8) & (a > .5) & ~((e > .02) & ~(cv2.dilate(q.astype(np.uint8), M.ELL(6)) > 0))      # red pixels around the near eye, far eye excluded
        o.update(red_c=[float(np.nonzero(r)[1].mean()), float(np.nonzero(r)[0].mean())] if r.any() else None, red_out=int((r & (cv2.dilate(q.astype(np.uint8), M.ELL(4)) == 0)).sum()))
    # outline: mean L of thin shells inside and outside, against the smooth step between the clean sides
    d = np.where(a > .5, -cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform((a <= .5).astype(np.uint8), cv2.DIST_L2, 5)); o["prof"] = [float(L[(d >= r) & (d < r + 2)].mean()) for r in range(-12, 14, 2)]; o["g"] = cv2.resize(M.blur(L, 1.5), (OW // 4, OH // 4), interpolation=cv2.INTER_AREA).astype(np.float16); o["m"] = cv2.resize(rock.astype(np.uint8) * 255, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA) > 250; return o


def main():
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,codec_name,profile,width,height,r_frame_rate,nb_read_frames,pix_fmt,color_space,color_range:format=duration", "-of", "json", str(DST)], capture_output=True, text=True).stdout); print("ffprobe", p["streams"], p["format"], round(DST.stat().st_size / 1e6, 1), "MB")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(DST), "-pix_fmt", "yuv420p", "-f", "rawvideo", str(YUV)], check=True); n = YUV.stat().st_size // FO; x, fr = ramp(); t = x / FPS
    with Pool(4) as P: R = P.map(one, range(n), chunksize=5)
    print("colour leaks: blue frames", [(r["j"], r["blue"]) for r in R if r["blue"][0]][:12], "red frames", [(r["j"], r["red"]) for r in R if r["red"][0]][:12], "| largest sub-threshold piece", max(max(r["blue"][1], r["red"][1]) for r in R))
    ea = np.array([r.get("eye_a") if r.get("eye_a") is not None else np.nan for r in R]); at = lambda a, b: np.nanmedian(ea[(t >= a) & (t <= b)]); pu = np.array([r.get("pupil", np.nan) for r in R]); print("near eye a*: t0 %.1f  t13 %.1f  t18-22 %.1f  t29+ %.1f; pupil L max %.2f; no lit ring in %d frames" % (at(0, .3), at(12.7, 13.3), at(18, 22), at(29, 99), np.nanmax(pu), np.isnan(ea).sum()))
    off = np.array([np.hypot(*(np.array(r["red_c"]) - r["eye_c"])) if r.get("red_c") else np.nan for r in R]); sy = np.array([f[0] == "rife" for f in fr]); print("red against eye ellipse: centre offset real median %.2f max %.2f, synthetic median %.2f max %.2f px; red pixels > 4 px outside the ellipse, max %d" % (np.nanmedian(off[~sy]), np.nanmax(off[~sy]), np.nanmedian(off[sy]), np.nanmax(off[sy]), max(r.get("red_out", 0) for r in R)))
    from scipy.ndimage import gaussian_filter1d as gf
    for k in ("eel", "rock"): q = np.array([r[k] for r in R]); print(f"flicker {k}: std L, a, b", np.round((q - gf(q, 6, axis=0, mode="nearest")).std(0), 3), "max", np.round(np.abs(q - gf(q, 6, axis=0, mode="nearest")).max(0), 2))
    # shake: rock motion between output frames, at the picture centre
    G = [np.clip(r["g"].astype(np.float32) * 6, 0, 255).astype(np.uint8) for r in R]; V = [np.zeros(2)]
    for i in range(1, n):
        m = (R[i - 1]["m"] * 255).astype(np.uint8); q = cv2.goodFeaturesToTrack(G[i - 1], 400, .01, 6, mask=m); w, ok, _ = cv2.calcOpticalFlowPyrLK(G[i - 1], G[i], q, None, winSize=(21, 21), maxLevel=3); ok = ok.ravel() == 1; T, _ = cv2.estimateAffinePartial2D(q[ok], w[ok], method=cv2.RANSAC, ransacReprojThreshold=1.); c = np.array([OW / 8, OH / 8]); V.append(((T[:, :2] @ c + T[:, 2]) - c) * 4)
    V = np.array(V[1:]); d = np.diff(V, axis=0); print("shake: rms change of rock motion x %.2f y %.2f px" % tuple(np.sqrt((d ** 2).mean(0))), "without the ease ramps' own acceleration", np.round(np.sqrt(((d - gf(d, 4, axis=0)) ** 2).mean(0)), 2)); mad = np.array([np.abs(G[i].astype(np.int16) - G[i - 1]).mean() for i in range(1, n)]); print("no repeated frames: smallest frame-to-frame difference %.3f (median %.3f) at" % (mad.min(), np.median(mad)), int(mad.argmin()) + 1)
    pr = np.array([r["prof"] for r in R]); lo, hi = np.minimum(pr[:, 2], pr[:, -3]), np.maximum(pr[:, 2], pr[:, -3]); print("outline profile, mean L from 12 px inside to 14 px outside:", np.round(pr.mean(0), 1), "| undershoot max %.2f overshoot max %.2f" % ((lo[:, None] - pr[:, 3:-3]).max(), (pr[:, 3:-3] - hi[:, None]).max())); json.dump([{k: v for k, v in r.items() if k not in "gm"} for r in R], open(WORK / "accept.json", "w"))


if __name__ == "__main__": main()
