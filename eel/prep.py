"""1. decode to raw 4:2:0, proxies of all source frames, photo pairs   2. denoise the used pictures at full resolution
python -m eel.prep decode | photos <folder> | denoise k n"""
import subprocess, sys, time, shutil
from .base import *


def decode():
    if not RAW.exists() or RAW.stat().st_size != FB * NSRC:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(SRC), "-an", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", str(RAW)], check=True)
    n = RAW.stat().st_size / FB; print("decoded frames", n); assert n == NSRC
    P = np.stack([np.rint(small(raw(i)) * 255).astype(np.uint8) for i in range(NSRC)]); np.save(WORK / "proxy.npy", P)
    d = np.array([np.abs(P[i].astype(np.int16) - P[i - 1]).mean() for i in range(1, NSRC)]); print("frame-to-frame MAD: min %.3f median %.3f max %.3f, duplicates (<0.05): %s" % (d.min(), np.median(d), d.max(), (np.flatnonzero(d < .05) + 1).tolist()[:20]))


def photos(folder):
    """graded = 736 px wide, ungraded = 1448 px wide; both are located in the clip, names follow the frame"""
    P = np.load(WORK / "proxy.npy"); (REPO / "refs").mkdir(exist_ok=True); hp = lambda z: (lambda y: y - cv2.GaussianBlur(y, (0, 0), 12))(cv2.GaussianBlur(np.log(luma(z).astype(np.float32) + .02), (0, 0), 1.))
    G = np.stack([hp(p.astype(np.float32) / 255)[::2, ::2].ravel() for p in P]); G -= G.mean(1, keepdims=True); G /= np.linalg.norm(G, axis=1, keepdims=True)
    for f in sorted(Path(folder).glob("*.jpg")):
        x = photo(f)
        if x.shape[1] not in (736, 1448): print(f.name, x.shape, "comparison sheet, not used"); continue
        s = small(x)
        if x.shape[1] == 1448: d = np.abs(P.astype(np.float32) - s * 255).reshape(NSRC, -1).mean(1); n = int(d.argmin()); info = "MAD %.2f, next best outside +-2 frames %.2f" % (d[n], np.delete(d, np.arange(max(n - 2, 0), min(n + 3, NSRC))).min()); kind = "ungraded"
        else: h = hp(s)[::2, ::2].ravel(); h = (h - h.mean()) / np.linalg.norm(h - h.mean()); c = G @ h; n = int(c.argmax()); info = "correlation %.3f" % c[n]; kind = "graded"
        k = min(ANCHOR, key=lambda q: abs(ANCHOR[q] - n)); shutil.copy(f, REPO / "refs" / f"{kind}_{k}.jpg"); print(f.name, kind, k, "frame", n, "t %.2f" % (n / FPS), info)
    for k, n in ANCHOR.items():
        a, b = small(raw(n)) * 255, small(photo(REPO / f"refs/ungraded_{k}.jpg")) * 255; e = a - b; print(k, "video - ungraded photo: mean RGB", np.round(e.reshape(-1, 3).mean(0), 2), "MAD %.2f" % np.abs(e).mean())


def test_pictures():
    U = np.array(used()); return sorted({int(U[np.abs(U / FPS - t).argmin()]) for t in ((0, 2, 5, 8, 10.5, 13.8) if CLIP == 2 else (0, 2.1, 5, 8, 11, 14, 16.5, 20, 21.62, 25, 30.26, 33))})


def denoise(k, n):
    from pipeline import denoise as DN
    cv2.setNumThreads(1); DEN.mkdir(exist_ok=True); U = used(); first = test_pictures(); mine = first[k::n] + [i for i in np.array_split(np.array(U), n)[k].tolist() if i not in first]; C = {}; t0 = time.time(); c = 0
    for i in mine:
        if (DEN / f"{i:04d}.png").exists(): continue
        nb = [(d, j) for d in (1, 2) for j in (i - d, i + d) if 0 <= j < NSRC]
        for j in [i] + [q for _, q in nb]:
            if j not in C: C[j] = raw(j)
        for j in [j for j in C if j < i - 2]: del C[j]
        o = np.clip(DN.spatial(DN.temporal(C[i], [(d, C[j]) for d, j in nb])), 0, 1); save16(DEN / f"tmp{k}.png", o); (DEN / f"tmp{k}.png").rename(DEN / f"{i:04d}.png"); c += 1
        if c in (1, 3) or c % 25 == 0: print(f"[den{k}] f{i} {c}/{len(mine)} {(time.time() - t0) / c:.1f} s/picture", flush=True)
    print(f"[den{k}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "decode": decode()
    elif a[0] == "photos": photos(a[1])
    else: denoise(int(a[1]), int(a[2]))
