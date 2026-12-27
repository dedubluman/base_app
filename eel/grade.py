"""6. matte at output size + render() of every used picture -> work/graded/NNNN.png (16 bit), NNNN_a.png (alpha, 16 bit), NNNN_e.png (eyes)
python -m eel.grade k n [--frames a,b] [--force]"""
import sys, time, argparse
from .base import *
from .masks import one_blob, mask
from .eyes import load as eyes, far_mask
from .cam import cam
from .look import looks


def matte(n, src, C, r=4, eps=3e-4):
    """SAM mask straight to output px (cubic, on the logits, so the contour stays exact), guided filter on luma within 6 px of its edge. On flat rock that filter spreads the edge
    over about 15 px, which render() turns into a bright rim, so the transition is brought back to the width of the real edge in the footage (about 4 px)"""
    z = np.load(MASKS / f"{n:04d}.npz"); T = np.vstack([C, [0, 0, 1]])
    if str(z["how"]) == "flow": q, G = M.blur(mask(n), 1.) - .5, np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]])
    else: x0, y0, s = z["crop"]; k = 288 / s; q = np.clip(z["logits"].astype(np.float32), -8, 8); b = one_blob(q > 0); q = np.where(b > 0, np.maximum(q, .05), np.minimum(q, -.05)); G = np.array([[k, 0, (.5 - x0) * k - .5], [0, k, (.5 - y0) * k - .5], [0, 0, 1]])
    S = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]]); m = one_blob(cv2.warpAffine(q.astype(np.float32), (G @ T @ S)[:2], (2 * OW, 2 * OH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=-8) > 0); a = M.blur(cv2.resize(m.astype(np.float32), (OW, OH), interpolation=cv2.INTER_AREA), .8)
    y = luma(cv2.warpAffine(src, C, (OW, OH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)).astype(np.float32); m = (a > .5).astype(np.uint8); band = (cv2.dilate(m, M.ELL(6)) > 0) & (cv2.erode(m, M.ELL(6)) == 0)
    g = M.blur((guided_filter(y, a, r, eps) > .5).astype(np.float32), 1.3); return np.where(band, np.clip(g, 0, 1), m).astype(np.float32)


def contour(o, a, r, e=0., ks=.5, ko=.9, so=12.):
    """no dark outline the photos do not have. The look leaves the hole beside neck and throat 1-3 L lighter than photos A, B, C and the turning edge of the skin 1-3 L darker, so skin that is
    brighter than the hole in the footage ends up darker than it, as a thin black line. Only there, both sides meet half way. o: graded Lab, a: alpha, r: raw L in output px, e: eyes (left alone)"""
    m = (a > .5).astype(np.uint8); di, do = cv2.distanceTransform(m, cv2.DIST_L2, 5), cv2.distanceTransform(1 - m, cv2.DIST_L2, 5); near = ((a < .02) & (do > 4) & (do < 28)).astype(np.float32); c = M.blur(near, 8.); H, Hr = M.mb(o[..., 0], near, 8.), M.mb(r, near, 8.); hole = (1 - M.ss(19, 23, Hr)) * M.ss(.01, .04, c)
    D = np.maximum(H - o[..., 0], 0) * hole * M.ss(2, 6, M.blur(r, 1.) - Hr) * (1 - M.ss(16, 30, di)) * M.ss(.02, .5, a) * (1 - e); q = ((di > 1) & (di < 16)).astype(np.float32); out = M.mb(D, q, so) * M.ss(.002, .03, M.blur(q, so)) * (1 - M.ss(4, 42, do)) * (1 - M.ss(19, 23, M.blur(r, 1.5)))
    L = o[..., 0] + a * ks * M.blur(D, .8); n = np.maximum(L - (1 - a) * np.minimum(ko * out, .6 * L), 0); x = o.copy(); x[..., 0] = n; x[..., 1:] *= np.where(n < L, n / np.maximum(L, .05), 1)[..., None]; return x


def render(n, src, C, E, B, G):
    """M.render() as supplied, plus contour() and one thing the user asked for afterwards: the far eye is red too. It gets the look of the near eye at full strength, on SAM's own mask and to the end
    (the supplied code tints it at half strength and stops at t 29.4)"""
    x = M.lab(cv2.warpAffine(src.astype(np.float32), C, (OW, OH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)); s = np.hypot(C[0, 0], C[1, 0]); I = np.linalg.inv(np.vstack([C, [0, 0, 1]])); Y, X = np.mgrid[0:OH, 0:OW].astype(np.float32)
    q = np.array(E[n]["near"]); q[2:4] *= 1. if CLIP == 1 else 1.13; near = [*(I @ [q[0], q[1], 1])[:2], q[2] / s, q[3] / s, q[4] - np.degrees(np.arctan2(C[1, 0], C[0, 0]))]; a = M.edge(x, matte(n, src, C), max(round(6 * OW / 1080), 2)); e = np.maximum(M.ellipse(near, X, Y, 2.), far_mask(n, C, x[..., 0], a) if CLIP == 1 else 0)
    o = (M.grade if CLIP == 1 else lambda *q: K2.grade(M, *q))(B, G, x, a, e, M.weights(n / FPS), (X + .5) / OW * 2 - 1, (Y + .5) / OH * 2 - 1, W / 736 / s); return M.rgb(contour(o, a, x[..., 0], e)), a, e


def picture(n, C, E, B, G, dst=GRD, k=0):
    o, a, e = render(n, den(n), C[n], E, B, G)
    cv2.imwrite(str(dst / f"{n:04d}_a.png"), np.rint(np.clip(a, 0, 1) * 65535).astype(np.uint16)); cv2.imwrite(str(dst / f"{n:04d}_e.png"), np.rint(e * 255).astype(np.uint8)); save16(dst / f"tmp{k}.png", o); (dst / f"tmp{k}.png").rename(dst / f"{n:04d}.png"); return o, a, e


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--force", action="store_true"); a = ap.parse_args(); cv2.setNumThreads(1); GRD.mkdir(exist_ok=True)
    B, G = looks(); C, E = cam(), eyes(); todo = [i for i in ([int(v) for v in a.frames.split(",")] if a.frames else used())[a.k::a.n] if a.force or not (GRD / f"{i:04d}.png").exists()]; t0 = time.time()
    for c, i in enumerate(todo):
        picture(i, C, E, B, G, k=a.k)
        if c == 1 or c % 25 == 0: d = (time.time() - t0) / (c + 1); print(f"[grade{a.k}] {c + 1}/{len(todo)} f{i} {d:.1f} s/picture ETA {d * (len(todo) - c - 1) / 60:.0f} min", flush=True)
    print(f"[grade{a.k}] done", flush=True)
