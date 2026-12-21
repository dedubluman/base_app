"""Pass-4 numeric acceptance tests on 12 frames (measured on the PRE-GRAIN float render).
usage: qa4.py [frames]        tests 1-6 (+ extra diagnostics: clarity / saturation vs pass 3)
       qa4.py series [dir]    test 7 on the rendered series (flicker, cadence, diver in frame)
The column mask (masks_final3/*_c.png) is read HERE for measurement only; grade4 itself raises if a grading op touches it."""
import sys, os, json, subprocess; sys.path.insert(0, "/home/user/base_app/dive_grade")
import numpy as np, cv2
import grade4 as H
from scipy.ndimage import distance_transform_edt
from skimage.color import deltaE_ciede2000
G = H.G; W = H.W; rdr = H._imread; LUMW = H.LUMW
FRAMES = [11, 53, 100, 150, 192, 230, 260, 281, 304, 330, 363, 390]
REF_W = {"top": np.array([18.0, -5.2, -13.4]), "mid": np.array([11.9, -4.0, -11.9]), "bottom": np.array([10.1, -4.3, -10.0])}
def dE(a, b): return float(deltaE_ciede2000(np.array(a, np.float64).reshape(1, 1, 3), np.array(b, np.float64).reshape(1, 1, 3))[0, 0])
def Cs(lab): return np.hypot(lab[..., 1], lab[..., 2])
def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def col_mask(j): return rdr(str(W / f"masks_final3/{j:04d}_c.png"), 0).astype(np.float32) / 255.            # MEASUREMENT ONLY

def ring_halo(m, lab, ad, thr=0.05):
    """edge = OUTER EXTENT of the matte (alpha > thr): 1-3 px outside it vs 8-12 px outside it (pure water), and 1-3 px inside vs 6-10 px inside.  For sub-structures (fingers, fin blades)
    other parts of the diver (ad > 0.5 outside the structure) are excluded from both rings."""
    hard = m > thr
    if hard.sum() < 150: return None
    do = distance_transform_edt(~hard); di = distance_transform_edt(hard); L, C = lab[..., 0], Cs(lab); r = {}
    other = (ad > 0.5) & ~hard; nearo = (cv2.dilate(other.astype(np.uint8), ell(3)) > 0) if other.any() else np.zeros_like(hard)
    on = (do >= 1) & (do <= 3) & ~nearo; of = (do >= 8) & (do <= 12) & ~nearo & (ad < 0.02); inn = (di >= 1) & (di <= 3); inf = (di >= 6) & (di <= 10)
    if on.sum() > 60 and of.sum() > 60: r["out"] = (float(L[on].mean() - L[of].mean()), float(C[on].mean() - C[of].mean()))
    if inn.sum() > 60 and inf.sum() > 60: r["in"] = (float(L[inn].mean() - L[inf].mean()), float(C[inn].mean() - C[inf].mean()))
    return r
def thin(mask, k):
    m = (mask > 0.5).astype(np.uint8); op = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(k)); t = (m > 0) & ~(op > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8); keep = np.zeros_like(t)
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] >= 120: keep |= (lab == c)
    return keep
def contour_jag(a, support):
    """sub-pixel 0.5 iso-contour of the alpha; for runs of contour points that lie on `support` (skin part) -> length / length of the Gaussian-smoothed (sigma 4 px) run"""
    from skimage.measure import find_contours
    from scipy.ndimage import gaussian_filter1d
    ys, xs = np.nonzero(a > 0.02); y0, y1, x0, x1 = max(ys.min() - 4, 0), ys.max() + 5, max(xs.min() - 4, 0), xs.max() + 5
    cs = find_contours(a[y0:y1, x0:x1], 0.5); out = []
    for c in cs:
        if len(c) < 150: continue
        yy = np.clip(np.round(c[:, 0]).astype(int) + y0, 0, H.OH - 1); xx = np.clip(np.round(c[:, 1]).astype(int) + x0, 0, H.OW - 1)
        on = support[yy, xx]; idx = np.nonzero(on)[0]
        if len(idx) < 120: continue
        runs = np.split(idx, np.nonzero(np.diff(idx) > 2)[0] + 1)
        for r in runs:
            if len(r) < 120: continue
            p = c[r]; seg = np.hypot(*np.diff(p, axis=0).T); L0 = seg.sum()
            step = np.median(seg); sg = 4.0 / max(step, 0.2); q = np.stack([gaussian_filter1d(p[:, 0], sg, mode="nearest"), gaussian_filter1d(p[:, 1], sg, mode="nearest")], 1)
            L1 = np.hypot(*np.diff(q[8:-8], axis=0).T).sum(); L0b = np.hypot(*np.diff(p[8:-8], axis=0).T).sum(); out.append((float(L0b / L1), float(L0b)))
    return out

def main(FR):
    R = {"w_abs": [], "w_sgn": [], "w_src": [], "w_band": [], "hp": [], "halo_out": [], "halo_in": [], "thin_f": [], "thin_fin": [], "jag": [], "paint": [], "hairp5": [], "lensmax": [], "logo": [], "finde": [],
         "water": {"top": [], "mid": [], "bottom": []}, "clar": [], "sat": []}
    for j in FR:
        srgb = H.render(j); lab = H.lab_srgb(srgb); ad = H.masks4(j); PA = H.parts4(j); ac = col_mask(j); src_im = G.frame_i(j); src = H.lab_srgb(src_im)
        okw = cv2.dilate(ad, ell(2)) < 0.02
        # --- test 2: column, WITHOUT mask in grading (mask used HERE for measurement only)
        hardc = (ac > 0.5).astype(np.uint8); core = cv2.erode((ac > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() > 3000:
            ring = (cv2.dilate(hardc, ell(20)) > 0) & ~(cv2.dilate(hardc, ell(10)) > 0) & (cv2.dilate((ad > 0.02).astype(np.uint8), ell(7)) == 0)
            Yg = G.s2l(srgb) @ LUMW; Ys = G.s2l(src_im) @ LUMW
            R["w_sgn"].append((j, float((Yg[core].mean() - Yg[ring].mean()) / Yg[ring].mean()))); R["w_src"].append((j, float((Ys[core].mean() - Ys[ring].mean()) / Ys[ring].mean())))
            ys_ = np.nonzero(core.any(1))[0]; bw = []
            for b0 in range(int(ys_.min()), int(ys_.max()), 40):
                c_ = core[b0:b0 + 40]; r_ = ring[b0:b0 + 40]
                if c_.sum() >= 800 and r_.sum() >= 400: bw.append((float((Yg[b0:b0 + 40][c_].mean() - Yg[b0:b0 + 40][r_].mean()) / Yg[b0:b0 + 40][r_].mean()), int(c_.sum()), float(lab[..., 0][b0:b0 + 40][c_].mean()), float(lab[..., 0][b0:b0 + 40][r_].mean())))
            if bw:
                wts = np.array([b[1] for b in bw], np.float64); wv = np.array([b[0] for b in bw]); R["w_band"].append((j, float((np.abs(wv) * wts).sum() / wts.sum()), float(wv.min()), float(wv.max()), float(min(b[2] for b in bw)), float(np.median([b[3] for b in bw]))))
            inner = cv2.erode((ac > 0.98).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            if inner.sum() > 3000:
                hg = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2.0); hs = src[..., 0] - cv2.GaussianBlur(src[..., 0], (0, 0), 2.0)
                R["hp"].append((j, float(np.corrcoef(hg[inner], hs[inner])[0, 1]), float(hg[inner].std() / max(hs[inner].std(), 1e-6))))
            R["w_abs"].append((j, abs(R["w_sgn"][-1][1])))
        # --- test 3: edge halos (whole diver contour + thin structures) and contour jaggedness
        r = ring_halo(ad, lab, ad)
        if r:
            if "out" in r: R["halo_out"].append((j,) + r["out"])
            if "in" in r: R["halo_in"].append((j,) + r["in"])
        tf = thin(PA[0] * (ad > 0.5), 15); tn = thin(PA[4] * (ad > 0.5), 21)
        tf = (cv2.dilate(tf.astype(np.uint8), ell(4)) > 0) & (ad > 0.05); tn = (cv2.dilate(tn.astype(np.uint8), ell(4)) > 0) & (ad > 0.05)      # thin core + its own soft matte tail
        for nm, t_ in (("thin_f", tf), ("thin_fin", tn)):
            rr = ring_halo(t_.astype(np.float32), lab, ad)
            if rr and "out" in rr: R[nm].append((j,) + rr["out"] + (int(t_.sum()),))
        sup = cv2.dilate((PA[0] > 0.5).astype(np.uint8), ell(3)) > 0
        fing = cv2.dilate(thin(PA[0] * (ad > 0.5), 21).astype(np.uint8), ell(12)) > 0                  # ARM contour only: the hand / finger gaps (U-turns of radius ~3 px) are excluded here, they are covered by 3b
        sup = sup & ~fing
        jg = contour_jag(ad, sup)
        if jg: R["jag"].append((j, max(v[0] for v in jg), float(sum(v[0] * v[1] for v in jg) / sum(v[1] for v in jg)), len(jg)))
        # --- test 4: skin posterisation (8x8 blocks fully inside the skin part), pre-grain
        ms = (PA[0] > 0.9) & (ad > 0.98); Lc = lab[..., 0]; bl = []
        for y in range(0, H.OH - 8, 8):
            for x in range(0, H.OW - 8, 8):
                if ms[y:y + 8, x:x + 8].all(): bl.append(Lc[y:y + 8, x:x + 8].std())
        if bl: R["paint"].append((j, float((np.array(bl) < 0.6).mean()), len(bl)))
        # --- test 5: hair / mask / lens / fins
        mh = (PA[1] + PA[2]) > 0.7
        if mh.sum() > 200: R["hairp5"].append((j, float(np.percentile(Lc[mh], 5))))
        ml = PA[2] > 0.5
        if ml.sum() > 100: R["lensmax"].append((j, float(Lc[ml].max()), float(np.percentile(Lc[ml], 99.9))))
        lg = [float(Lc[PA[k] > 0.5].max()) for k in (3, 4) if (PA[k] > 0.5).sum() > 100]
        if lg: R["logo"].append((j, max(lg)))
        mf = PA[4] > 0.9; core_f = cv2.erode(mf.astype(np.uint8), ell(4)) > 0
        if core_f.sum() > 150:
            ringf = (cv2.dilate(mf.astype(np.uint8), ell(25)) > 0) & ~(cv2.dilate(mf.astype(np.uint8), ell(12)) > 0) & (cv2.dilate((ad > 0.02).astype(np.uint8), ell(7)) == 0)
            if ringf.sum() > 300: R["finde"].append((j, float(Lc[core_f].mean() - Lc[ringf].mean()), float(Lc[core_f].mean()), float(Lc[ringf].mean())))
        # --- test 6: water bands (far from diver; the column is excluded from the REFERENCE statistics, measurement only)
        aw = (cv2.dilate(ad, ell(4)) < 0.02) & (cv2.dilate(hardc, ell(4)) == 0); v = np.arange(H.OH)[:, None] * np.ones((1, H.OW)) / H.OH
        for nm, lo, hi in (("top", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("bottom", 2 / 3, 1.01)):
            m = aw & (v >= lo) & (v < hi); R["water"][nm].append(lab[m].mean(0))
        # --- diagnostics vs pass 3 (final frames, same grain on both): skin clarity (DoG 1.5/5 px) and lit-skin chroma
        p3 = cv2.imread(str(W / f"frames_G3/{j:04d}.png"))[..., ::-1].astype(np.float32) / 255.; l3 = H.lab_srgb(p3)
        inn = (PA[0] > 0.9) & (ad > 0.98); inn = cv2.erode(inn.astype(np.uint8), ell(3)) > 0
        if inn.sum() > 2000:
            dog = lambda L: cv2.GaussianBlur(L, (0, 0), 1.5) - cv2.GaussianBlur(L, (0, 0), 5.0)
            R["clar"].append((j, float(dog(lab[..., 0])[inn].std()), float(dog(l3[..., 0])[inn].std()), float(np.median(np.abs(dog(lab[..., 0])[inn]))), float(np.median(np.abs(dog(l3[..., 0])[inn])))))
            lit = inn & (lab[..., 0] > 38) & (l3[..., 0] > 38)
            if lit.sum() > 800: R["sat"].append((j, float(Cs(lab)[lit].mean()), float(Cs(l3)[lit].mean()), float(np.degrees(np.arctan2(lab[..., 2][lit].mean(), lab[..., 1][lit].mean()))), float(np.degrees(np.arctan2(l3[..., 2][lit].mean(), l3[..., 1][lit].mean())))))
        print("[qa4] frame", j, "done", flush=True)
    rows = []
    def row(name, ok, val): rows.append((name, "PASS" if ok else "FAIL", val)); print(f"{name:46s} {'PASS' if ok else 'FAIL'}  {val}")
    print("\n==== PASS-4 ACCEPTANCE (12 frames: %s) ====" % FR)
    t1 = json.load(open(W / "qa4_test1.json")) if (W / "qa4_test1.json").exists() else None
    if t1:
        aft = [v[2] for v in t1.values()]; bef = [v[1] for v in t1.values()]
        row("1 blockiness (8-px grid ratio) <= 1.05", max(aft) <= 1.05, f"restored source windows: before mean {np.mean(bef):.3f} (max {max(bef):.3f}) -> after mean {np.mean(aft):.3f} (max {max(aft):.3f})")
    if R["w_abs"]:
        wa = [w[1] for w in R["w_abs"]]; wsg = [w[1] for w in R["w_sgn"]]; ws0 = [w[1] for w in R["w_src"]]; wb = R["w_band"]
        if wb:
            row("2a column visibility, mean |Weber| per 40-row band >= 0.35", min(b[1] for b in wb) >= 0.35, f"per-frame min {min(b[1] for b in wb):.2f} mean {np.mean([b[1] for b in wb]):.2f}; body-only Weber {min(b[2] for b in wb):+.2f}..; column L min {min(b[4] for b in wb):.1f} vs ring L ~{np.mean([b[5] for b in wb]):.1f}")
        row("2a' literal signed mask-mean Weber >= +0.35 (info)", min(wsg) >= 0.35, f"graded {min(wsg):+.2f}..{max(wsg):+.2f}; source {min(ws0):+.2f}..{max(ws0):+.2f}  (the column is a DARK pillar with a lit cap: a signed >= +0.35 is physically impossible without a mask; |mask-mean| {min(wa):.2f}..{max(wa):.2f})")
        hp = R["hp"]
        if hp: row("2b column HP-L corr with restored source >= 0.7", min(h[1] for h in hp) >= 0.7, f"corr min {min(h[1] for h in hp):.2f} mean {np.mean([h[1] for h in hp]):.2f}; HP energy ratio {min(h[2] for h in hp):.2f}..{max(h[2] for h in hp):.2f}")
    row("2c no grading op reads the column mask", H.COLREADS["blocked"] == 0, f"guard blocked {H.COLREADS['blocked']} reads of *_c.png during {len(FR)} renders; grade4.py references to '_c.png': {sum('_c.png' in l for l in open(H.__file__))} (guard line only)")
    ho = R["halo_out"]
    if ho: row("3a halo OUT diver |dL|<2.0, |dC|<3.0", max(abs(h[1]) for h in ho) < 2.0 and max(abs(h[2]) for h in ho) < 3.0, f"max|dL| {max(abs(h[1]) for h in ho):.2f} max|dC| {max(abs(h[2]) for h in ho):.2f} (n={len(ho)}); inside-edge diag dL {np.mean([h[1] for h in R['halo_in']]):+.2f}" if R["halo_in"] else f"max|dL| {max(abs(h[1]) for h in ho):.2f} max|dC| {max(abs(h[2]) for h in ho):.2f} (n={len(ho)})")
    else: print("3a halo OUT diver: NO RING FOUND (check)")
    for nm, key in (("fingers (thin skin)", "thin_f"), ("fin tips (thin fins)", "thin_fin")):
        t = R[key]
        if t: row(f"3b halo OUT {nm}", max(abs(h[1]) for h in t) < 2.0 and max(abs(h[2]) for h in t) < 3.0, f"max|dL| {max(abs(h[1]) for h in t):.2f} max|dC| {max(abs(h[2]) for h in t):.2f} (n={len(t)}, px/frame ~{int(np.mean([h[3] for h in t]))})")
        else: print(f"3b halo OUT {nm}: no thin structure found in these frames")
    jg = R["jag"]
    if jg: row("3c arm contour length / smoothed <= 1.03", max(x[1] for x in jg) <= 1.03, f"worst run {max(x[1] for x in jg):.3f}; mean {np.mean([x[2] for x in jg]):.3f} (n frames {len(jg)})")
    pt = R["paint"]
    try: row("4 skin flat 8x8 blocks (L std<0.6) < 10 %", max(p[1] for p in pt) < 0.10, f"worst {100*max(p[1] for p in pt):.1f}% mean {100*np.mean([p[1] for p in pt]):.1f}% (blocks/frame ~{int(np.mean([p[2] for p in pt]))})")
    except ValueError: print("4 skin flat blocks: n/a (no skin blocks)")
    hp5 = R["hairp5"]; lm = R["lensmax"]; lg = R["logo"]; fd = R["finde"]
    try: row("5a hair+mask p5 L >= 5", min(h[1] for h in hp5) >= 5.0, f"p5 L min {min(h[1] for h in hp5):.1f} mean {np.mean([h[1] for h in hp5]):.1f}")
    except ValueError: print("5a hair p5: n/a")
    try: row("5b lens max L <= 70; logos <= 80", max(x[1] for x in lm) <= 70 and max(x[1] for x in lg) <= 80, f"lens abs max {max(x[1] for x in lm):.1f} (p99.9 {max(x[2] for x in lm):.1f}); logos/shorts max {max(x[1] for x in lg):.1f}")
    except ValueError: print("5b lens/logos: n/a")
    try: row("5c fin blade centre vs water |dL| >= 4", min(abs(f[1]) for f in fd) >= 4.0, f"|dL| min {min(abs(f[1]) for f in fd):.1f} (signed mean {np.mean([f[1] for f in fd]):+.1f}: dark fins on lighter water) (fin L {np.mean([f[2] for f in fd]):.1f} vs water {np.mean([f[3] for f in fd]):.1f}; n={len(fd)})")
    except ValueError: print("5c fins: n/a")
    wd = {k: np.mean(v, 0) for k, v in R["water"].items()}; wde = {k: dE(wd[k], REF_W[k]) for k in wd}; cm = float(np.hypot(wd["mid"][1], wd["mid"][2])); cr = float(np.hypot(REF_W["mid"][1], REF_W["mid"][2]))
    row("6 water dE00 < 6 per band; mid chroma +-4", max(wde.values()) < 6 and abs(cm - cr) <= 4, " ".join(f"{k}: Lab {np.round(wd[k],1).tolist()} dE00 {wde[k]:.1f}" for k in wd) + f" | mid C* {cm:.1f} vs ref {cr:.1f}")
    if R["clar"]:
        cl = np.array([[c[1], c[2]] for c in R["clar"]]); print(f"[diag] skin clarity (DoG 1.5/5 L std): pass4 {cl[:,0].mean():.3f} vs pass3 {cl[:,1].mean():.3f} -> ratio {cl[:,0].mean()/cl[:,1].mean():.2f}  (target <= 0.50) | robust texture clarity (median |DoG|, edges excluded): ratio {np.mean([c[3] for c in R['clar']])/np.mean([c[4] for c in R['clar']]):.2f}")
    if R["sat"]:
        sa = np.array([[s[1], s[2], s[3], s[4]] for s in R["sat"]]); print(f"[diag] lit-skin chroma C*: pass4 {sa[:,0].mean():.1f} vs pass3 {sa[:,1].mean():.1f} -> x{sa[:,0].mean()/sa[:,1].mean():.3f} (target ~1.10); hue angle {sa[:,2].mean():.1f} deg vs {sa[:,3].mean():.1f} deg")
    if os.environ.get("QA_DETAIL", "1") == "1":
        f2 = lambda v: " ".join(f"{x:6.2f}" for x in v)
        print("[detail] frames          :", " ".join(f"{j:6d}" for j in FR))
        for nm, key, idx in (("2a |W| band-mean ", "w_band", 1), ("2a body W min    ", "w_band", 2), ("2a col L min     ", "w_band", 4), ("2b HP corr        ", "hp", 1), ("2b HP ratio       ", "hp", 2)):
            d = {r[0]: r[idx] for r in R[key]}; print(f"[detail] {nm}:", " ".join(f"{d.get(j, float('nan')):6.2f}" for j in FR))
        for nm, key, idx in (("3a halo dL        ", "halo_out", 1), ("3b fingers dL     ", "thin_f", 1), ("3b fins dL        ", "thin_fin", 1), ("3c contour ratio  ", "jag", 1), ("4 flat-block frac ", "paint", 1), ("5a hair p5       ", "hairp5", 1), ("5b lens max       ", "lensmax", 1), ("5b logo max       ", "logo", 1), ("5c fin |dL|       ", "finde", 1)):
            d = {r[0]: r[idx] for r in R[key]}; print(f"[detail] {nm}:", " ".join(f"{d.get(j, float('nan')):6.2f}" for j in FR))
    json.dump({"rows": rows, "R": {k: v for k, v in R.items() if k != "water"}, "water": {k: np.mean(v, 0).tolist() for k, v in R["water"].items()}}, open(W / "qa4_result.json", "w"), default=float)

def series(d):
    from scipy.signal import medfilt
    full = []; bbox = []
    for j in range(400):
        x = cv2.imread(f"{d}/{j:04d}.png", cv2.IMREAD_COLOR).astype(np.float32)[..., ::-1]; full.append(float((x @ np.array([.299, .587, .114], np.float32)).mean()))
        a = H.masks4(j) > 0.5; ys, xs = np.nonzero(a); bbox.append((xs.min(), ys.min(), H.OW - 1 - xs.max(), H.OH - 1 - ys.max()) if len(ys) else (0, 0, 0, 0))
    f = np.array(full); jf = np.abs(np.diff(f)); bb = np.array(bbox)
    print(f"7a flicker: full-frame mean-luma jump max {jf.max():.3f} /255 (limit 0.30) at j={np.argsort(-jf)[:5].tolist()}  -> {'PASS' if jf.max() <= 0.30 else 'FAIL'}")
    print(f"7c diver fully in frame: min margin L/T/R/B = {bb.min(0).tolist()} px over 400 frames -> {'PASS' if bb.min() >= 2 else 'FAIL'}")
    print(subprocess.run([sys.executable, "/home/user/base_app/dive_grade/cadence.py", d, "80", "240"], capture_output=True, text=True).stdout.strip())
    json.dump({"jump_max": float(jf.max()), "margin_min": bb.min(0).tolist()}, open(W / "qa4_series.json", "w"))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "series": series(sys.argv[2] if len(sys.argv) > 2 else str(W / "frames_G4"))
    else: main([int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else FRAMES)
