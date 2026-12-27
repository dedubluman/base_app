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
    # both eyes: the near one is the right-hand piece of the eye mask, the far one the piece 1.5 to 5 half lengths to its left
    k, l, s, c = cv2.connectedComponentsWithStats((e > .5).astype(np.uint8)); P = sorted([i for i in range(1, k) if s[i, 4] >= 15], key=lambda i: -c[i][0])
    for nm, i in (("eye", next(iter(P), None)), ("far", max(P[1:], key=lambda i: s[i, 4], default=None))):
        if i is None: continue
        q = l == i; lit = q & (L > 12); other = (cv2.dilate(((e > .02) & (np.abs(np.arange(OW) - c[i][0])[None] > .5 * abs(c[P[0]][0] - (c[P[1]][0] if len(P) > 1 else c[P[0]][0] - 80)))).astype(np.uint8), M.ELL(4)) > 0); r = (cv2.dilate(q.astype(np.uint8), M.ELL(22)) > 0) & (A > 14) & (L > 8) & (a > .5) & ~other      # red pixels around this eye, the other eye excluded
        o.update({nm + "_a": float(np.median(A[lit])) if lit.any() else None, nm + "_b": float(np.median(B[lit])) if lit.any() else None, nm + "_n": int(q.sum()), nm + "_p": float(np.percentile(L[q], 5)), nm + "_c": c[i].tolist(), nm + "_red": float(np.maximum(A - 5, 0)[cv2.dilate(q.astype(np.uint8), M.ELL(8)) > 0].sum()), nm + "_rc": [float(np.nonzero(r)[1].mean()), float(np.nonzero(r)[0].mean())] if r.any() else None, nm + "_out": int((r & (cv2.dilate((e > .3).astype(np.uint8), M.ELL(4)) == 0)).sum())})
    # outline: mean L of thin shells inside and outside, against the smooth step between the clean sides
    d = np.where(a > .5, -cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform((a <= .5).astype(np.uint8), cv2.DIST_L2, 5)); o["prof"] = [float(L[(d >= r) & (d < r + 2)].mean()) for r in range(-12, 14, 2)]; o["g"] = cv2.resize(M.blur(L, 1.5), (OW // 4, OH // 4), interpolation=cv2.INTER_AREA).astype(np.float16); o["m"] = cv2.resize(rock.astype(np.uint8) * 255, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA) > 250; return o


def main():
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,codec_name,profile,width,height,r_frame_rate,nb_read_frames,pix_fmt,color_space,color_range:format=duration", "-of", "json", str(DST)], capture_output=True, text=True).stdout); print("ffprobe", p["streams"], p["format"], round(DST.stat().st_size / 1e6, 1), "MB")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(DST), "-pix_fmt", "yuv420p", "-f", "rawvideo", str(YUV)], check=True); n = YUV.stat().st_size // FO; x, fr = ramp(); t = x / FPS
    with Pool(4) as P: R = P.map(one, range(n), chunksize=5)
    print("colour leaks: blue frames", [(r["j"], r["blue"]) for r in R if r["blue"][0]][:12], "red frames", [(r["j"], r["red"]) for r in R if r["red"][0]][:12], "| largest sub-threshold piece", max(max(r["blue"][1], r["red"][1]) for r in R))
    from scipy.ndimage import gaussian_filter1d as gf
    sy = np.array([f[0] == "rife" for f in fr])
    for nm, w in (("eye", "near eye"), ("far", "far eye"))[:3 - CLIP]:
        g = lambda k: np.array([np.nan if r.get(nm + k) is None else r[nm + k] for r in R], float); ea, eb = g("_a"), g("_b"); at = lambda q, a, b: np.nanmedian(q[(t >= a) & (t <= b)]); off = np.array([np.hypot(*(np.array(r[nm + "_rc"]) - r[nm + "_c"])) if r.get(nm + "_rc") else np.nan for r in R]); red = g("_red"); red = (red - gf(red, 3, mode="nearest")) / np.maximum(gf(red, 3, mode="nearest"), 1) * 100
        print(f"{w}: in {int((~np.isnan(ea)).sum())} of {n} frames; lit ring a* / b*", " ".join(f"t{a:g}-{b:g} {at(ea, a, b):.1f}/{at(eb, a, b):.1f}" for a, b in ((0, .3), (6, 7), (9.5, 10.5), (12.7, 13.3), (15, 17), (18, 22), (24, 26), (29, 99))[:4 if CLIP == 2 else 8]), f"; darkest 5 % L: median {np.nanmedian(g('_p')):.1f} max {np.nanmax(g('_p')):.2f}")
        print(f"   red against its mask: centre offset real median {np.nanmedian(off[~sy]):.2f} max {np.nanmax(off[~sy]):.2f}, synthetic median {np.nanmedian(off[sy]) if sy.any() else 0:.2f} max {np.nanmax(off[sy]) if sy.any() else 0:.2f} px; red pixels > 4 px outside, max {max(r.get(nm + '_out', 0) for r in R)}; redness from frame to frame rms {np.nanstd(red):.1f} %, max {np.nanmax(np.abs(red)):.1f} %")
    for k in ("eel", "rock"): q = np.array([r[k] for r in R]); print(f"flicker {k}: std L, a, b", np.round((q - gf(q, 6, axis=0, mode="nearest")).std(0), 3), "max", np.round(np.abs(q - gf(q, 6, axis=0, mode="nearest")).max(0), 2))
    # shake: rock motion between output frames, at the picture centre
    G = [np.clip(r["g"].astype(np.float32) * 6, 0, 255).astype(np.uint8) for r in R]; V = [np.zeros(2)]
    for i in range(1, n):
        m = (R[i - 1]["m"] * 255).astype(np.uint8); q = cv2.goodFeaturesToTrack(G[i - 1], 400, .01, 6, mask=m); w, ok, _ = cv2.calcOpticalFlowPyrLK(G[i - 1], G[i], q, None, winSize=(21, 21), maxLevel=3); ok = ok.ravel() == 1; T, _ = cv2.estimateAffinePartial2D(q[ok], w[ok], method=cv2.RANSAC, ransacReprojThreshold=1.); c = np.array([OW / 8, OH / 8]); V.append(((T[:, :2] @ c + T[:, 2]) - c) * 4)
    V = np.array(V[1:]); d = np.diff(V, axis=0); print("shake: rms change of rock motion x %.2f y %.2f px" % tuple(np.sqrt((d ** 2).mean(0))), "without the ease ramps' own acceleration", np.round(np.sqrt(((d - gf(d, 4, axis=0)) ** 2).mean(0)), 2)); mad = np.array([np.abs(G[i].astype(np.int16) - G[i - 1]).mean() for i in range(1, n)]); print("no repeated frames: smallest frame-to-frame difference %.3f (median %.3f) at" % (mad.min(), np.median(mad)), int(mad.argmin()) + 1)
    pr = np.array([r["prof"] for r in R]); lo, hi = np.minimum(pr[:, 2], pr[:, -3]), np.maximum(pr[:, 2], pr[:, -3]); print("outline profile, mean L from 12 px inside to 14 px outside:", np.round(pr.mean(0), 1), "| undershoot max %.2f overshoot max %.2f" % ((lo[:, None] - pr[:, 3:-3]).max(), (pr[:, 3:-3] - hi[:, None]).max())); json.dump([{k: v for k, v in r.items() if k not in "gm"} for r in R], open(WORK / "accept.json", "w"))


if __name__ == "__main__": main()
