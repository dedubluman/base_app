import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"
pred = load_predictor()
for j in (19, 175, 315):
    d = W / "sam_tmp_F"; 
    if d.exists(): shutil.rmtree(d)
    d.mkdir()
    im = cv2.imread(str(W / f"frames_I/{j:04d}.png"), cv2.IMREAD_UNCHANGED); u8 = np.clip(im / 257. + .5, 0, 255).astype(np.uint8)
    for i in range(2): cv2.imwrite(str(d / f"{i:05d}.jpg"), u8, [cv2.IMWRITE_JPEG_QUALITY, 95])
    a = cv2.imread(str(W / f"masks_final/{j:04d}_d.png"), 0) > 127; dist = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    for txt in ("fin", "diving fin", "flipper", "swim fin", "black diving fin"):
        out = run_session(pred, d, [{"frame_index": 0, "text": txt}], direction="forward")
        objs = out.get(0, {}); desc = []
        for o, (m, p) in objs.items():
            ys, xs = np.nonzero(m); 
            if len(xs): desc.append((int(m.sum()), [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], round(float(dist[m].min()), 1), round(float(p), 2)))
        print(f"[fin-test] frame {j} '{txt}': {desc}", flush=True)
