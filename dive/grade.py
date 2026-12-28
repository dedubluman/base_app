"""Look fit and grade of one picture: divelook.py as it stands. python -m dive.grade fit | run k n [frames]"""
import sys, json, pickle, os, time
import numpy as np, cv2
from pipeline.common import *
from pipeline import tested as T
import divelook as DL
from . import cam as CM, sam_np as SM
OW, OH = CM.OW, CM.OH; ELL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); CL = ("skin", "shorts", "gear"); FPS = 15.; TA, TB = 1.4, 241 / 15
to_rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
name = lambda i: i if i == "still" else f"{i:04d}"
def rd(d, i): return cv2.imread(str(WORK / d / f"{name(i)}.png"), cv2.IMREAD_UNCHANGED)
def small(im): return cv2.resize(im, (T.W, T.H), interpolation=cv2.INTER_AREA)
def masks_small(i): m = small(rd("mask", i).astype(np.float32) / 255); c = small(rd("cls", i)[..., ::-1].astype(np.float32) / 255); return m, c
def bad_of(m): return cv2.dilate((m > .02).astype(np.uint8), ELL(6)) > 0
def unborder(x, b=10): return np.pad(x[b:-b, b:-b], ((b, b), (b, b), (0, 0)), mode="edge")


def pairs():
    o = {}
    for r, i in (("A", "still"), ("B", 241)):
        s = small(load16(WORK / "still.png") if i == "still" else load16(WORK / "den" / f"{i:04d}.png")); ref = cv2.imread(str(REPO / f"input/ref_{r}.jpg"))[..., ::-1].astype(np.float32) / 255; g = lambda x: cv2.createCLAHE(3).apply((luma(x) * 255).astype(np.uint8)).astype(np.float32); w = np.eye(2, 3, dtype=np.float32)
        try: cc, w = cv2.findTransformECC(g(s), g(ref), w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), (np.pad(np.ones((T.H - 40, T.W - 40), np.uint8), 20)), 5)
        except cv2.error as e: print("ECC", r, e)
        print(r, "registration", w.round(4).tolist()); ref = cv2.warpAffine(ref, w, (T.W, T.H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); o[r] = (unborder(s), unborder(ref.clip(0, 1)), *masks_small(i))
    return o


def fit():
    from skimage.color import deltaE_ciede2000 as dE; Q = pairs(); R = dict(D={})
    for r, (s, g, m, c) in Q.items():
        S, G = T.lab(s), T.lab(g); bad = bad_of(m); R["M" + r] = M = T.fit_sea(S, G, bad); l = DL.low(S, bad)
        for j, k in enumerate(CL): R["D"][r, k] = DL.fit_class([(S, G, (c[..., j] > .5) & (m > .5))])
        w = 0. if r == "A" else 1.; b = T.big(T.base(M, l)); bg = DL.water(M, M, w, S, b, b, T.big(l)); al = m; fg = DL.diver({(q, k): R["D"][r, k] for q in "AB" for k in CL}, w, S, {k: c[..., j] * (cv2.dilate((m > .02).astype(np.uint8), ELL(2)) > 0) for j, k in enumerate(CL)})
        out = bg * (1 - al[..., None]) + fg * al[..., None]; e = dE(out, G); f = dE(S, G); wt = ~bad; d = cv2.erode((m > .5).astype(np.uint8), ELL(1)) > 0; bl = dE(T.blur(out, 1), T.blur(G, 1))
        print(f"{r}: water {f[wt].mean():.1f} -> {e[wt].mean():.2f} (blur1 {bl[wt].mean():.2f}) | diver {f[d].mean():.1f} -> {e[d].mean():.2f} (blur1 {bl[d].mean():.2f}) |", {k: round(float(e[d & (c[..., j] > .5)].mean()), 2) for j, k in enumerate(CL)}); save16(WORK / f"fit_{r}.png", to_rgb(out))
    pickle.dump(R, open(WORK / "looks.pkl", "wb"))


def warp(im, X, Y, sc, fl=cv2.INTER_LANCZOS4):
    im = cv2.GaussianBlur(im, (0, 0), .42 * np.sqrt(max(sc * sc - 1, .01))) if fl == cv2.INTER_LANCZOS4 and sc > 1 else im
    return cv2.remap(im, X - .5, Y - .5, fl, borderMode=cv2.BORDER_REPLICATE)


def at(m, X, Y): h, w = m.shape[:2]; return cv2.remap(m.astype(np.float32), X * (w / 3840) - .5, Y * (h / 3360) - .5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def picture(i, C): c = C[str(i)]; X, Y = CM.xy(c); full = load16(WORK / "den" / f"{i:04d}.png"); return c, X, Y, full, np.clip(warp(full, X, Y, c["w"] / OW), 0, 1)


def alpha(i, X, Y, L):
    """soft edge: MatAnyone 2 kept within this picture's own SAM mask +3 px / -4 px; without a matte the SAM mask itself (feathered ~1 px)"""
    s = at(rd("mask", i).astype(np.float32) / 255, X, Y).clip(0, 1); f = WORK / "mat" / f"{i:04d}.png"; b = (s > .5).astype(np.uint8); feather = np.clip((cv2.GaussianBlur(s, (0, 0), .8) - .5) * 1.6 + .5, 0, 1)
    if f.exists(): a = cv2.imread(str(f), 0).astype(np.float32) / 255; dif = cv2.GaussianBlur(np.abs(a - feather), (0, 0), 3); w = 1 - T.ss(.25, .5, dif); a = w * a + (1 - w) * feather
    else: a = feather
    a = np.where(cv2.erode(b, ELL(4)) > 0, 1., a) * (cv2.dilate(b, ELL(3)) > 0); return a.astype(np.float32), s


def render(i, R, C, parts=False):
    c, X, Y, full, rgb = picture(i, C); t = i / FPS; k = 1080 / c["w"] * 3840 / 1060; w = DL.weight(t); m, _ = masks_small(i); p = T.lab(small(full)); l = DL.low(p, bad_of(m)); L = T.lab(rgb); ls = at(l, X, Y); la, lb = at(T.base(R["MA"], l), X, Y), at(T.base(R["MB"], l), X, Y)
    a0, s = alpha(i, X, Y, L); a, F, P = T.edge(L, a0); cl = at(rd("cls", i)[..., ::-1].astype(np.float32) / 255, X, Y).clip(0, 1); near = cv2.dilate((a > .01).astype(np.uint8), ELL(3)) > 0
    bg = DL.water(R["MA"], R["MB"], w, P, la, lb, ls, k); fg = DL.diver(R["D"], w, F, {n: cl[..., j] * near for j, n in enumerate(CL)}, k); out = bg * (1 - a[..., None]) + fg * a[..., None]
    y = L[..., 0]; bp = cv2.GaussianBlur(y, (0, 0), .8) - cv2.GaussianBlur(y, (0, 0), 3.); e = np.sqrt(np.maximum(cv2.GaussianBlur(bp * bp, (0, 0), 7), 0)); sh = T.ss(.7, 1.8, e); ed = np.clip(cv2.GaussianBlur(cv2.dilate((4 * a * (1 - a)).astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 1.5) * 1.4, 0, 1); sh = np.maximum(sh * (1 - a), a) * (1 - ed)
    return (to_rgb(out), sh, a) if not parts else (to_rgb(out), sh, a, dict(L=L, bg=bg, s=s, cl=cl, X=X, Y=Y, rgb=rgb, k=k, w=w))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "fit": fit(); raise SystemExit
    k, n = int(sys.argv[2]), int(sys.argv[3]); R = pickle.load(open(WORK / "looks.pkl", "rb")); C = json.loads((WORK / "cam.json").read_text()); F = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else CM.used(); od = WORK / "crop"; od.mkdir(exist_ok=True); t0 = time.time(); d = 0
    for i in F[k::n]:
        f = od / f"{i:04d}.png"
        if f.exists() and len(sys.argv) <= 4: continue
        o, sh, a = render(i, R, C); cv2.imwrite(str(od / f"{i:04d}_sharp.png"), (sh * 255 + .5).astype(np.uint8)); cv2.imwrite(str(od / f"{i:04d}_a.png"), (a * 255 + .5).astype(np.uint8)); save16(od / f"tmp{k}.png", o); os.replace(od / f"tmp{k}.png", f); d += 1
        if d in (1, 5) or d % 25 == 0: print(k, i, d, round((time.time() - t0) / d, 1), "s each", flush=True)
    print(k, "done", flush=True)
