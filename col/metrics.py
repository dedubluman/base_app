"""python col/metrics.py GRADED.mp4 OUT.json   -- numeric QA of a graded render against the ORIGINAL video (cv2 decode, full-res by default;
FULL=0 for half-res). Water = everything farther than 15 px from any mask."""
import sys, json, os; sys.path.insert(0, "/home/user/base_app")
import numpy as np, cv2
from col.grade2 import column_weights
SRC = "inputs/column.mov"; W, H = (1080, 1920) if os.environ.get("FULL", "1") == "1" else (540, 960)
OBJS = {"frag": ["sculpt_r", "sculpt_ul"], "amph": ["pile", "amph_l"]}
NEW = []; K = np.array([.114, .587, .299], np.float32)
_cache = {}
def mk(n, f):
    for d in ("col/refined", "col/masks2_refined"):
        p = f"{d}/{n}/{f:05d}.png"
        if os.path.exists(p): return cv2.resize(cv2.imread(p, 0), (W, H), interpolation=cv2.INTER_AREA) > 127
    return None
def lab8(bgr):
    l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32); return l[..., 0] * 100 / 255, l[..., 1] - 128, l[..., 2] - 128
er = lambda m, k: cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
di = lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
def lapv(y, sel): return float(cv2.Laplacian(y, cv2.CV_32F)[sel].var())
def frame_metrics(i, fo, fg, full=True):
    yo, yg = fo.astype(np.float32) @ K, fg.astype(np.float32) @ K
    col = mk("column", i); allm = np.zeros((H, W), bool)
    for n in ["column", "sculpt_r", "sculpt_ul", "amph_l", "pile"] + NEW:
        mm = mk(n, i); allm |= mm if mm is not None else False
    water = ~di(allm, 31); ratio = float(yg[water].mean() / max(1e-3, yo[water].mean()))
    if not full: return None, ratio
    r = {"f": i}; rgb = fg[:, :, ::-1]; Lc, ac, bc = lab8(fg); w = water; R = rgb[..., 0][w]; we = er(w, 5)
    r["water"] = dict(R_mean=float(R.mean()), R_median=float(np.median(R)), pct_R_lt8=float((R < 8).mean() * 100), pct_R_ge16=float((R >= 16).mean() * 100),
        rgb_mean=[float(rgb[..., c][w].mean()) for c in range(3)], hue_deg=float(np.median(cv2.cvtColor(fg, cv2.COLOR_BGR2HSV)[..., 0][w]) * 2),
        V_median=float(np.median(fg.max(2)[w])), V_p5=float(np.percentile(fg.max(2)[w], 5)), V_p95=float(np.percentile(fg.max(2)[w], 95)), G_mean=float(rgb[..., 1][w].mean()), sat_mean=float(cv2.cvtColor(fg, cv2.COLOR_BGR2HSV)[..., 1][w].mean()), lap_ratio=lapv(yg, we) / max(1e-6, lapv(yo, we)))
    lf = cv2.GaussianBlur(yg, (0, 0), 40 * W / 1080); r["lowfreq_range_p95_p5"] = float(np.percentile(lf, 95) - np.percentile(lf, 5))
    if col is not None and col.sum() > 500:
        ys = cv2.cvtColor(fo, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255; wc, ws, wb = column_weights(ys, col.astype(np.float32)); cm = er(col, 3)
        for nm, wt in (("capital", wc), ("shaft", ws), ("base", wb)):
            sel = cm & (wt > .6)
            if sel.sum() < 100: continue
            d = dict(n=int(sel.sum()), L=float(np.median(Lc[sel])), a=float(np.median(ac[sel])), b=float(np.median(bc[sel])),
                     near_black_pct=float((yg[sel] < 20).mean() * 100), clip_pct=float((fg[sel].max(1) >= 252).mean() * 100))
            if nm == "capital": d["lap_ratio"] = lapv(yg, sel) / max(1e-6, lapv(yo, sel))
            r[nm] = d
        c8 = col.astype(np.uint8); dl = lambda k: cv2.dilate(c8, np.ones((k, k), np.uint8)) > 0
        ring = dl(9) & ~dl(3); far = dl(51) & ~dl(31); ring &= ~(allm & ~col); far &= ~(allm & ~col)
        rr = yg[ring].mean() / max(1e-3, yo[ring].mean()); rf = yg[far].mean() / max(1e-3, yo[far].mean())
        Lo_, ao, bo = lab8(fo); Co = np.hypot(ao, bo); Cg = np.hypot(ac, bc)
        cr = Cg[ring].mean() / max(1e-3, Co[ring].mean()); cf = Cg[far].mean() / max(1e-3, Co[far].mean())
        r["halo"] = dict(ring=float(rr), far=float(rf), diff_pct=float((rr / rf - 1) * 100), chroma_diff_pct=float((cr / cf - 1) * 100))
        # band within 120 px of the column vs water at equal distance elsewhere (aura test): mean V
        dist = cv2.distanceTransform((~col).astype(np.uint8), cv2.DIST_L2, 5); band = (dist > 20) & (dist < 120) & water; ref_ = (dist > 200) & water
        Vm = fg.max(2).astype(np.float32); rat = []
        for y0 in range(0, H, 60):
            bb_, ff_ = band[y0:y0 + 60], ref_[y0:y0 + 60]
            if bb_.sum() > 300 and ff_.sum() > 300: rat.append(Vm[y0:y0 + 60][bb_].mean() / Vm[y0:y0 + 60][ff_].mean())
        r["aura"] = dict(band_over_far_equal_height=float(np.mean(rat)) if rat else None)
    for nm, names in OBJS.items():
        mm = np.zeros((H, W), bool)
        for n in names:
            x = mk(n, i); mm |= x if x is not None else False
        mm = er(mm, 3)
        if mm.sum() > 200: r[nm] = dict(n=int(mm.sum()), L=float(np.median(Lc[mm])), a=float(np.median(ac[mm])), b=float(np.median(bc[mm])), L_p10=float(np.percentile(Lc[mm], 10)), L_p90=float(np.percentile(Lc[mm], 90)))
    for n in NEW:
        x = mk(n, i)
        if x is not None and er(x, 3).sum() > 60:
            sel = er(x, 3); r[n] = dict(n=int(sel.sum()), L=float(np.median(Lc[sel])), a=float(np.median(ac[sel])), b=float(np.median(bc[sel])))
    return r, ratio
def summarise(res):
    def agg(key, sub):
        v = [f[key][sub] for f in res["frames"] if key in f and sub in f[key]]; return float(np.mean(v)) if v else None
    S = {k: {sub: agg(k, sub) for sub in subs} for k, subs in dict(water=["R_mean", "R_median", "pct_R_lt8", "pct_R_ge16", "hue_deg", "V_median", "V_p5", "V_p95", "G_mean", "sat_mean", "lap_ratio"],
         capital=["L", "a", "b", "clip_pct", "lap_ratio"], shaft=["L", "a", "b", "near_black_pct"], base=["L", "a", "b"], frag=["L", "a", "b", "L_p10", "L_p90"],
         amph=["L", "a", "b"], halo=["ring", "far", "diff_pct", "chroma_diff_pct"], aura=["band_over_far_equal_height"]).items()}
    for n in NEW: S[n] = {k: agg(n, k) for k in ("L", "a", "b")}
    S["lowfreq_range"] = float(np.mean([f["lowfreq_range_p95_p5"] for f in res["frames"]])); return S

import subprocess
class Rd:
    """ffmpeg bt709 tv->full decoder (cv2.VideoCapture assumes bt601 and shifts hue)."""
    def __init__(s, path):
        pr = subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height","-of","csv=p=0",path],capture_output=True,text=True).stdout.strip().split(",")
        s.w, s.h = int(pr[0]), int(pr[1])
        s.p = subprocess.Popen(["ffmpeg","-v","error","-i",path,"-vf","scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=bgr24","-f","rawvideo","-"],stdout=subprocess.PIPE)
    def read(s):
        b = s.p.stdout.read(s.w*s.h*3)
        if len(b) < s.w*s.h*3: return False, None
        return True, np.frombuffer(b, np.uint8).reshape(s.h, s.w, 3).copy()
if __name__ == "__main__":
    G, OUT = sys.argv[1], sys.argv[2]; co, cg = Rd(SRC), Rd(G); res = {"frames": []}; series = []; i = 0
    SAMPLE = set(range(0, 454, 30)) | {453}
    while True:
        a, fo = co.read(); b, fg = cg.read()
        if not (a and b): break
        if fo.shape[1] != W: fo = cv2.resize(fo, (W, H), interpolation=cv2.INTER_AREA)
        if fg.shape[1] != W: fg = cv2.resize(fg, (W, H), interpolation=cv2.INTER_AREA)
        r, ratio = frame_metrics(i, fo, fg, i in SAMPLE); series.append(ratio)
        if r is not None: res["frames"].append(r)
        i += 1
    s = np.array(series); res["water_luma_ratio"] = dict(std=float(s.std()), max_step=float(np.abs(np.diff(s)).max()), n=int(len(s)), mean=float(s.mean()))
    res["summary"] = summarise(res); json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res["summary"])); print("water_luma_ratio", res["water_luma_ratio"])
