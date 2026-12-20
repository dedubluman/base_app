import sys, pickle; sys.path.insert(0, "/home/user/base_app/dive_grade")
from sam_parts import *
a, b = 0, 10; n = 10; x0, y0, x1, y1 = chunk_box(a, b); d = W / "sam_tmp_PC"
if d.exists(): shutil.rmtree(d)
d.mkdir()
for k in range(n):
    im = cv2.imread(str(W / f"frames_D/{a+k:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
    cv2.imwrite(str(d / f"{k:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
pred = load_predictor(); C = install_cache(pred); res = {}
for txt, det in [("snorkel mask", 0.2), ("goggles", 0.2), ("diving mask", 0.2), ("wristwatch", 0.2), ("watch", 0.2)]:
    pred.model.score_threshold_detection = det; t0 = time.time()
    out, pf = run_part(pred, d, n, txt, 0.2)
    print(f"[mw] '{txt}' det>{det}: pf {pf} {time.time()-t0:.0f}s areas/frame:", [[int(m.sum()) for m, p in out.get(k, {}).values()] for k in range(n)], "probs", [[round(p, 2) for m, p in out.get(k, {}).values()] for k in range(n)], flush=True)
    res[txt] = out
pickle.dump({"crop": (x0, y0, x1, y1), "res": res}, open(W / "parts_mw.pkl", "wb"))
