"""python p3/render3.py lut | full OUT.mp4 [crf] [primary_only]
Single pass from the ORIGINAL: 16-bit decode -> float32 -> preclean -> 65^3 .cube LUT -> secondaries -> static light -> one quantisation inside the x264 encode (no dither unless Encode.dither)."""
import sys, json, time, os; sys.path.insert(0, "/home/user/base_app")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2
from shades.io import probe, iter_frames
from p3.enc import Encoder3
from shades.config import Encode
from p3.primary import *; from p3.pipeline import *; from p3 import secondary as SC
SRCP = Path("/home/user/base_app/inputs/column.mov"); info = probe(SRCP); CUBE = "/home/user/base_app/p3/primary.cube"
EXP = json.load(open("/home/user/base_app/p3/exposure.json")); BETA = float(os.environ.get("BETA", "0.6"))
_lut = None; PO = False; DITH = float(os.environ.get("DITH", "0"))
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def profile(delta, m, R=25):
    """mean of delta vs signed distance (px) from the 0.5 contour of matte m; bins -R..R"""
    b = m > .5
    if b.sum() < 300 or (~b).sum() < 300: return None
    din = cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 5); dout = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    d = np.where(b, -din + .5, dout - .5); sel = np.abs(d) <= R; idx = np.round(d[sel]).astype(int) + R
    s = np.bincount(idx, weights=delta[sel], minlength=2 * R + 1); n = np.bincount(idx, minlength=2 * R + 1); return s, n
def work(a):
    global _lut
    i, x = a
    if _lut is None: _lut = load_cube(CUBE)
    ctx = SC.context(i); mt = SC.mattes(x, ctx)
    P = render(x, _lut, sec=None, primary_only=True)
    y = P if PO else np.clip(SC.apply(render(x, _lut, sec=None, primary_only=True) if False else None, x, ctx, mt=mt) if False else 0, 0, 1)
    return i, P, mt, ctx
def work2(a):
    global _lut
    i, x = a
    if _lut is None: _lut = load_cube(CUBE)
    ctx = SC.context(i); mt = SC.mattes(x, ctx)
    x = np.clip(x * float((EXP['M'] / EXP['m'][i]) ** BETA), 0, 1)              # damp frame-to-frame brightness flicker (partial exposure trim)
    xc = preclean(x, OPT); Pn = apply_lut(np.clip(xc, 0, 1), _lut)                 # primary (pre-light)
    L = vignette(*x.shape[:2], OPT)
    P = np.clip(rfloor(Pn * L), 0, 1); y = P if PO else np.clip(rfloor(SC.apply(Pn, x, ctx, mt=mt) * L), 0, 1)
    qa = {"cap_area": float((mt["cap"] > .5).sum()), "shaft_area": float((mt["shaft"] > .5).sum()), "dark_area": float((mt["dark"] > .5).sum())}
    if i % 3 == 0 and not PO:
        lp, ly = cv2.cvtColor(P, cv2.COLOR_RGB2LAB), cv2.cvtColor(y, cv2.COLOR_RGB2LAB); dL = np.abs(lp[..., 0] - ly[..., 0]); dc = np.hypot(lp[..., 1] - ly[..., 1], lp[..., 2] - ly[..., 2]); de = np.hypot(dL, dc)
        for k in ("cap", "shaft", "dark"):
            pr = profile(de, mt[k])
            if pr is not None: qa["prof_" + k] = (pr[0].tolist(), pr[1].tolist())
    return i, y, qa
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "lut":
        bake_lut(TH, 65, CUBE, "underwater primary"); print("wrote", CUBE)
    elif mode == "full":
        dst = Path(sys.argv[2]); crf = int(sys.argv[3]) if len(sys.argv) > 3 else 16; PO = len(sys.argv) > 4
        enc = Encoder3(SRCP, dst, info, crf=crf, dither=DITH); t0 = time.time(); QA = {}
        def init(po):
            global PO; PO = po
        with Pool(4, initializer=init, initargs=(PO,)) as pool:
            for k, (i, y, qa) in enumerate(pool.imap(work2, enumerate(iter_frames(SRCP, info)), chunksize=1)):
                enc.write(y); QA[i] = qa
                if k % 20 == 0: print(k, round(time.time() - t0), flush=True)
        enc.close(); json.dump(QA, open(str(dst) + ".qa.json", "w")); print("DONE", k + 1, round(time.time() - t0))
