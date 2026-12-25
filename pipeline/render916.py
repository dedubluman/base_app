"""One used picture from start to end (recipe of the brief): one Lanczos warp of the denoised ROI to 1080x1920 (float), alpha and clean colours on
both sides of his edge, sea look (A/B by depth), reef look under the seabed mask and after the whip, skin / gear look on him, composite in Lab.
   python -m pipeline.render916 k n [--frames a,b] [--out crop]   -> work/crop/NNNN.png (16 bit) + NNNN_sharp.png (where the finish may sharpen)"""
import argparse, json, pickle, time
import numpy as np, cv2
from .common import *
from . import plan as PL, masks as MK, tested as TS, gearfit as GF, alpha916 as AL, lookt as LT
from .fitlooks import guided_ch
OW, OH = AL.OW, AL.OH; ELL = MK.ELL; F_ = PL.FPS; tA = ANCHORS[1] / F_
to_rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
RIPPLE, BED = (1.8, .8, .5), (.4, .25, .15)                    # clarity on the reef water (1.4 in the brief; 1.8 gives back the ripples lost to denoising and resampling) and on the seabed
ss = lambda a, b, x: float(TS.ss(a, b, np.float64(x)))


def small_at(m, X, Y):
    """W/4 x H/4 map of the full source frame -> output pixels"""
    h, w = m.shape[:2]; return cv2.remap(m.astype(np.float32), ((X + .5) * (w / PL.FW) - .5).astype(np.float32), ((Y + .5) * (h / PL.FH) - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def under(m, him):
    """map m continued below him (and his close surroundings, where the seabed prompts stop short) from the picture around him"""
    q = 4; w = cv2.resize((cv2.dilate(him.astype(np.uint8), ELL(14)) == 0).astype(np.float32), (OW // q, OH // q), interpolation=cv2.INTER_AREA); l = cv2.resize(m, (OW // q, OH // q), interpolation=cv2.INTER_AREA) * w; o = np.zeros_like(l); done = np.zeros(l.shape, bool)
    for g in (3, 8, 20, 50, 130): n = cv2.GaussianBlur(w, (0, 0), g); c = ~done & (n > .04); o[c] = (cv2.GaussianBlur(l, (0, 0), g) / np.maximum(n, 1e-4))[c]; done |= c
    f = cv2.resize(cv2.GaussianBlur(o, (0, 0), 1.5), (OW, OH), interpolation=cv2.INTER_LINEAR); z = cv2.GaussianBlur((cv2.dilate(him.astype(np.uint8), ELL(11)) > 0).astype(np.float32), (0, 0), 2.5); return m * (1 - z) + f * z


def seabed(i, X, Y, L, k, a=None):
    """soft seabed mask of this very picture: ~3 px feather on near rock, ~15 px where rock and water are equally bright (haze). L = background without him"""
    q = cv2.imread(str(WORK / "bed" / f"{i:04d}_t.png"), 0); m, cb = MK.bed288(i) if q is None else (None, None)                                        # the answers steadied over time (bedt), else this picture's own
    if q is None and (m is None or m.max() < .5): return np.zeros((OH, OW), np.float32)
    s = AL.from288(m, cb.astype(float), X, Y, .8) if q is None else cv2.resize(q.astype(np.float32) / 255, (OW, OH), interpolation=cv2.INTER_CUBIC)
    if a is not None and a.max() > .02: s = under(s, a > .02)
    b = TS.ss(.25, .75, s).astype(np.float32); near = np.clip(guided_filter(L[..., 0] / 100, cv2.GaussianBlur(b, (0, 0), 2.), 8, 4e-4), 0, 1); near = cv2.GaussianBlur(TS.ss(.15, .85, near), (0, 0), 1.1); hazy = cv2.GaussianBlur(b, (0, 0), 6.5)
    q = [cv2.resize(v, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA) for v in (b, L[..., 0])]; g = lambda v: cv2.GaussianBlur(v, (0, 0), 8); n1, n0 = g(q[0]), g(1 - q[0]); c = np.abs(g(q[0] * q[1]) / np.maximum(n1, .02) - g((1 - q[0]) * q[1]) / np.maximum(n0, .02)); f = cv2.resize(cv2.GaussianBlur(TS.ss(5., 14., c), (0, 0), 6), (OW, OH), interpolation=cv2.INTER_LINEAR); return (f * near + (1 - f) * hazy).astype(np.float32)


knee = lambda x, a, r: np.where(x > a, a + r * (1 - np.exp(-np.maximum(x - a, 0) / r)), x)                                                               # soft ceiling a + r


def bright_bed(P, ch, sb, R, k):
    """what the reef look loses on bright rock: its ceiling works on single pixels and flattens sand and rock near the light to one beige. Here the local mean is
    held at C's level (62 + 10) and the texture on it is kept up to 88, the photo's own highlights -> change of L*"""
    L = (TS.seabed_feats(P, ch) @ R["C"])[..., 0].astype(np.float32); low = cv2.GaussianBlur(L, (0, 0), 7 * k); old = np.where(L > 60, 60 + 16 * (1 - np.exp(-np.maximum(L - 60, 0) / 16)), L)
    return ((knee(knee(low, 62., 10.) + L - low, 78., 10.) - old) * sb * TS.ss(-24., -19., ch[..., 2])).astype(np.float32)


HUE = ((35, 45, 55, 65, 75, 87), (252., 254., 247., 232., 222., 216.), (29., 35., 37., 38., 40., 36.))                                                 # photo C: L* of its water -> hue (degrees), chroma


def cyan(o):
    """reef water keeps the hue of photo C at the same brightness (+- 8 degrees at most): the clear water of t 21-25 is bluer in the source and turned azure"""
    L, a, b = o[..., 0], o[..., 1], o[..., 2]; h = np.degrees(np.arctan2(b, a)) % 360; c = np.hypot(a, b); h0, c0 = (np.interp(L, HUE[0], v).astype(np.float32) for v in HUE[1:]); w = TS.ss(8., 16., c) * TS.ss(150., 175., h) * (1 - TS.ss(275., 300., h)); d = h - h0; h2 = np.radians(h + w * (np.sign(d) * knee(np.abs(d), 3., 5.) - d)); c2 = c + w * (knee(c, c0 + 3, 4.) - c)
    return np.stack([L, c2 * np.cos(h2), c2 * np.sin(h2)], -1).astype(np.float32)


DARK = ((13, 19, 26, 37), (-9., -11.2, -13., -13.8), (-5.8, -4.3, -.7, 1.8))                                                                          # photo C: L* of its dark reef -> a*, b*


def bed_guard(o, ch, t, k):
    """near rock and sand never brighter or warmer than in C (about 70, -9, 9), and its dark end rests where the photo's does (nothing below L* ~11.5, never warmer than there);
    seagrass (t 21.3-25, weaker green cast than near rock, less blue than the hazy slope) stays dark teal-green"""
    L, a, b = o[..., 0], o[..., 1], o[..., 2]; L = np.where(L < 17.5, 11.5 + 6 * np.exp((np.minimum(L, 17.5) - 17.5) / 6), L); w = 1 - TS.ss(14., 40., L)
    a, b = [v + w * np.minimum(np.interp(L, DARK[0], c).astype(np.float32) + 3 - v, 0) for v, c in ((a, DARK[1]), (b, DARK[2]))]; L, b = knee(L, 78., 10.), knee(b, 7.5, 2.5); hi = TS.ss(45., 62., L); a = a * (1 - hi) + knee(a, -10., 2.) * hi; g = ss(21., 21.5, t) * (1 - ss(25.2, 26.2, t))
    if g > 0: c = [cv2.GaussianBlur(ch[..., j], (0, 0), 9 * k) for j in (1, 2)]; w = g * (1 - TS.ss(16.5, 19.5, -c[0])) * TS.ss(-14.5, -10.5, c[1]); L, a, b = L + w * (.82 * knee(L, 38., 14.) - L), a + w * (knee(a, -15.5, 2.) - a), b + w * (knee(b, -9., 3.) - b)
    return np.stack([L, a, b], -1).astype(np.float32)


def clean_colour(L, a, P):
    """his own colour under a soft alpha: solved from the mixture with the water P, kept inside the range of the solid pixels around; where he is only a trace
    the nearest solid colour. (Borrowing alone lets sun-lit skin beside a black strap jump between the two from picture to picture)"""
    solid = cv2.erode((a > .97).astype(np.uint8), ELL(2)) > 0; F = TS.fill(L, solid); s = cv2.GaussianBlur(L, (0, 0), .8); k = ELL(14); hi = np.stack([cv2.dilate(np.where(solid, s[..., c], -999).astype(np.float32), k) for c in range(3)], -1); lo = -np.stack([cv2.dilate(np.where(solid, -s[..., c], -999).astype(np.float32), k) for c in range(3)], -1)
    S = np.clip((L - (1 - a)[..., None] * P) / np.maximum(a, .35)[..., None], lo - 1.5, hi + 1.5); w = (TS.ss(.35, .8, a) * (hi[..., 0] > -900) * ~solid)[..., None]; return ((1 - w) * F + w * S).astype(np.float32)


HEAD = ((2.4, -1.3, -.1), (1.6, -3.4, -.4), .28)                                                                                                      # photo minus gear transform on dive mask, snorkel and hair: A, B; contrast missing there


def head(i, X, Y, a, g):
    """soft map of dive mask, snorkel and hair (SAM parts of this picture), only where he is solid and classed as gear"""
    z = MK.load(i); cb = z["cb"].astype(float); h = np.maximum.reduce([AL.from288(z[f"p{n}"].astype(np.float32) / 255, cb, X, Y) for n, v in enumerate(MK.PARTS) if v in ("snorkel mask", "snorkel", "hair")])
    return cv2.GaussianBlur(cv2.dilate((h > .4).astype(np.float32), ELL(6)), (0, 0), 6) * g * cv2.GaussianBlur(cv2.erode((a > .97).astype(np.float32), ELL(3)), (0, 0), 1.)


class Renderer:
    def __init__(s):
        s.M = pickle.load(open(WORK / "looks.pkl", "rb")); s.G = GF.Gear(); f = WORK / "cast.json"; s.C = json.loads(f.read_text())

    def look(s, i):
        t = i / F_; q = s.C[str(i)]; return t, np.array(q["c"]), q["w"], ss(17.1, 17.6, t)

    def grade(s, i, M=None, alpha=None, parts=False):
        """-> graded RGB (float), sharpen mask; alpha = (a, gear) or None to read work/oa"""
        M, rgb, L = AL.picture(i, M); X, Y = AL.src_xy(M); k = PL.FW / TS.W / AL.sc(M); t, c, w, lit = s.look(i); a = g = None
        if t < PL.GONE + .1:
            if alpha is None: p = AL.OUT / f"{i:04d}.png"; a = cv2.imread(str(p), 0).astype(np.float32) / 255; g = cv2.imread(str(AL.OUT / f"{i:04d}_g.png"), 0) if a.max() > 0 else None; g = None if g is None else g.astype(np.float32) / 255
            else: a, g = alpha
        L2 = TS.lab(TS.to_cast(rgb, c, s.M["cA"])) if t < tA else L; him = a is not None and a.max() > .02
        if him: away = cv2.dilate((a > .03).astype(np.uint8), ELL(4)) == 0; P = TS.fill(L2, away); F = clean_colour(L, a, P if t >= tA else TS.fill(L, away))
        else: P = L2
        u = ss(19.3, 20.6, t); bg = 0; sb = seabed(i, X, Y, P, k, a) if t >= 16.2 else None
        if u < 1:
            f = LT.OD / f"{i:04d}.npz"; l = np.load(f)["l"] if f.exists() else LT.own_low(i, s.C, s.M)[0]; f = LT.OD / f"{i:04d}_s.npy"; lt = np.load(f) if f.exists() else l; lo = small_at(l, X, Y)
            for v, n in ((1 - w, "A"), (w, "B")):
                if v > 0: bg = bg + v * TS.sea(s.M[n], P, small_at(TS.base(s.M[n], lt), X, Y), lo, k)
        if sb is not None and (u > 0 or sb.max() > .01):
            R = s.M["R"]; fade = ss(25.0, 26.2, t); ch = guided_ch(P, k); rf = TS.reef(R, P, ch, sb, k, fade * small_at(R["res"], X, Y) if fade > 0 else 0.); m = sb[..., None]; wa = cyan(TS.clarity(rf, RIPPLE, k)); rf[..., 0] += bright_bed(P, ch, sb, R, k); rr = m * bed_guard(TS.clarity(rf, BED, k, .2), ch, t, k) + (1 - m) * wa; um = np.maximum(sb, u)[..., None]; bg = (1 - um) * bg + um * rr
        out = bg
        if him:
            sk = TS.skin(F, w, lit, k); cl = TS.clarity(sk, (.5, .3, .1), k, .1); er = cv2.GaussianBlur(cv2.erode((a > .97).astype(np.float32), ELL(3)), (0, 0), 1.); dv = sk.copy(); dv[..., 0] = sk[..., 0] + (cl[..., 0] - sk[..., 0]) * er; gm = g[..., None]; gr = s.G(F, w).astype(np.float32); hd = head(i, X, Y, a, g)
            if hd.max() > .05: y = gr[..., 0]; n = np.maximum(cv2.GaussianBlur(hd, (0, 0), 9 * k), 1e-3); lo_ = cv2.GaussianBlur(y * hd, (0, 0), 9 * k) / n; f = (hd * (1 - lit))[..., None]; gr = gr + f * ((1 - w) * np.array(HEAD[0], np.float32) + w * np.array(HEAD[1], np.float32)); gr[..., 0] += HEAD[2] * hd * (y - lo_)
            dv = (1 - gm) * dv + gm * gr; am = a[..., None]; out = (1 - am) * bg + am * dv
        o = to_rgb(out); sh = s.sharp(L, a, sb, k); return (o, sh, dict(a=a, g=g, sb=sb, P=P, bg=bg, M=M, k=k, w=w, L=L)) if parts else (o, sh)

    def sharp(s, L, a, sb, k):
        """1 on him, the stick, foam and textured reef; 0 on smooth water and across his edge"""
        y = L[..., 0]; bp = cv2.GaussianBlur(y, (0, 0), .8) - cv2.GaussianBlur(y, (0, 0), 3.); e = np.sqrt(np.maximum(cv2.GaussianBlur(bp * bp, (0, 0), 7), 0)); m = TS.ss(.7, 1.8, e)
        if a is not None and a.max() > .02: ed = np.clip(cv2.GaussianBlur(cv2.dilate((4 * a * (1 - a)).astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 1.5) * 1.4, 0, 1); m = np.maximum(m * (1 - a), a) * (1 - ed)
        return m.astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("k", type=int); ap.add_argument("n", type=int); ap.add_argument("--frames"); ap.add_argument("--out", default="crop"); a = ap.parse_args(); cv2.setNumThreads(1)
    R = Renderer(); od = WORK / a.out; od.mkdir(exist_ok=True); fr = ([int(v) for v in a.frames.split(",")] if a.frames else PL.used())[a.k::a.n]; t0 = time.time()
    for c, i in enumerate(fr):
        p = od / f"{i:04d}.png"
        if p.exists() and not a.frames: continue
        o, sh = R.grade(i); save16(od / f"tmp{a.k}.png", o); cv2.imwrite(str(od / f"{i:04d}_sharp.png"), cv2.resize((np.clip(sh, 0, 1) * 255).astype(np.uint8), (540, 960), interpolation=cv2.INTER_AREA)); (od / f"tmp{a.k}.png").rename(p)
        if c % 25 == 0: print(f"[r{a.k}] {c + 1}/{len(fr)} {(time.time() - t0) / (c + 1):.1f}s/picture", flush=True)
    print(f"[r{a.k}] done {time.time() - t0:.0f}s", flush=True)
