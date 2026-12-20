"""Pass-3 test 7 on the rendered series: flicker (per-frame mean-luminance jump) + cadence.  usage: qa3_series.py [dir] [lo hi]"""
import sys, os, json, subprocess; sys.path.insert(0, "/home/user/base_app/dive_grade"); os.environ["USE_PARTS"] = "1"
import numpy as np, cv2
W = "/home/user/base_app/work"; d = sys.argv[1] if len(sys.argv) > 1 else f"{W}/frames_G3"; lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (80, 240)
def series(dd):
    full, water = [], []
    for j in range(400):
        x = cv2.imread(f"{dd}/{j:04d}.png", cv2.IMREAD_COLOR).astype(np.float32)[..., ::-1]; y = x @ np.array([.299, .587, .114], np.float32)
        full.append(float(y.mean()))
        ad = cv2.imread(f"{W}/masks_final3/{j:04d}_d.png", 0); ac = cv2.imread(f"{W}/masks_final3/{j:04d}_c.png", 0)
        near = cv2.dilate(np.maximum(ad, ac), np.ones((25, 25), np.uint8)) < 5; water.append(float(y[near].mean()) if near.sum() > 50000 else np.nan)
    return np.array(full), np.array(water)
for nm, dd in (("pass3", d), ("pass2", f"{W}/frames_G")):
    f, w = series(dd); jf = np.abs(np.diff(f)); jw = np.abs(np.diff(w)); jw = jw[~np.isnan(jw)]
    # content-independent view: second difference (a smooth drift has ~0 second difference; a flicker spike does not)
    d2 = np.abs(np.diff(w, 2)); d2 = d2[~np.isnan(d2)]
    print(f"[flicker] {nm}: full-frame mean luma jump max {jf.max():.3f} p99 {np.percentile(jf,99):.3f} /255 ; water-only jump max {jw.max():.3f} p99 {np.percentile(jw,99):.3f} ; water 2nd-diff max {d2.max():.3f} p99 {np.percentile(d2,99):.3f}", flush=True)
    print(f"          worst full-frame jumps at j={np.argsort(-jf)[:5].tolist()} values {np.round(np.sort(jf)[::-1][:5],3).tolist()}")
    if nm == "pass3": json.dump({"full_jump_max": float(jf.max()), "water_jump_max": float(jw.max()), "water_d2_max": float(d2.max())}, open(f"{W}/qa3_flicker.json", "w"))
for dd in (d, f"{W}/frames_G"):
    print(subprocess.run([sys.executable, "/home/user/base_app/dive_grade/cadence.py", dd, str(lo), str(hi)], capture_output=True, text=True).stdout.strip())
