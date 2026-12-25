"""Full-frame (3840x3360) grade of the two anchor frames with the real pipeline; metrics vs the graded refs
(measured at the refs' 1060x927) and ONE side-by-side image."""
import sys, json
sys.path.insert(0, '/home/user/base_app')
import numpy as np, cv2
from pipeline.common import *
from pipeline import grade as GR, grade_fit as GF, params as PR
from pipeline.lut_fit import radius_map

P = PR.load_params(); DZ_ = PR.Dehaze()
rows, res = [], {}
for k in (1, 2):
    idx = ANCHORS[k]
    rgb = load16(DEN16 / f"{idx:04d}.png")
    A, D = DZ_.get(idx)
    ad = PR.diver_alpha_full(idx)
    out = GR.grade(rgb, A, D, P, ad, dbar=float(PR.dbar_all()[idx]), far=PR.far_args(idx))
    out = GR.apply_vignette(out, P["V"])               # full-frame vignette, as in the reference
    save16(WORK / f"anchor_out_{k}.png", out)
    small = np.clip(cv2.resize(out, (GF.RW, GF.RH), interpolation=cv2.INTER_AREA), 0, 1)
    ref = GF.load_ref(k)[0]
    de = deltaE2000(small, ref)
    sp_ = cv2.dilate((speck_mask(small, 0.03, 3) | speck_mask(ref, 0.03, 3)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    yo, yr = luma(small), luma(ref)
    hist = lambda y: np.cumsum(np.histogram(y, bins=256, range=(0, 1))[0]) / y.size
    hp = lambda y: float((y - cv2.GaussianBlur(y, (0, 0), 2)).std())
    res[k] = dict(frame=idx, dE00_mean=float(de[~sp_].mean()), dE00_median=float(np.median(de[~sp_])), dE00_p95=float(np.percentile(de[~sp_], 95)),
                  specks_excluded_pct=float(100 * sp_.mean()), hist_W1=float(np.abs(hist(yo) - hist(yr)).mean()), hp_ratio=hp(yo) / hp(yr),
                  luma_mean=[float(yo.mean()), float(yr.mean())], luma_p1_p50_p99_out=np.percentile(yo, [1, 50, 99]).round(4).tolist(), luma_p1_p50_p99_ref=np.percentile(yr, [1, 50, 99]).round(4).tolist())
    rows.append(np.concatenate([small, ref], 1))
    print(k, json.dumps(res[k]), flush=True)
sheet = np.ascontiguousarray(np.clip(np.concatenate(rows, 0) * 255 + 0.5, 0, 255).astype(np.uint8))
cv2.putText(sheet, "OURS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(sheet, "REFERENCE", (GF.RW + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 4, sheet.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(WORK / "anchor_sbs.jpg"), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
json.dump(res, open(WORK / "anchor_metrics.json", "w"))
print("mean dE2000 over anchors: %.3f" % np.mean([res[k]["dE00_mean"] for k in res]))
