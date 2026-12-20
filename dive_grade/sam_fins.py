"""Stage C2: text prompt 'fin' on the stretches where the 'person' tracks dropped a fin (found by the dark-blob/area QA).
   -> work/maskF/{j:04d}.png (union of fin objects touching the diver mask)"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
from scipy import ndimage as ndi
W = REPO / "work"; O = W / "maskF"; O.mkdir(exist_ok=True)
CL = [(0, 40), (146, 190), (268, 284), (296, 338)]
prog = O / "progress.json"; done = set(json.load(open(prog))["done"]) if prog.exists() else set()
pred = load_predictor()
for ci, (cs, ce) in enumerate(CL):
    if ci in done: continue
    t0 = time.time(); d = W / "sam_tmp_F"
    if d.exists(): shutil.rmtree(d)
    d.mkdir()
    for i in range(cs, ce):
        im = cv2.imread(str(W / f"frames_I/{i:04d}.png"), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(d / f"{i-cs:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    out = run_session(pred, d, [{"frame_index": (ce - cs) // 2, "text": "fin"}], direction="both"); got = 0
    for fi, objs in out.items():
        j = cs + fi; a = cv2.imread(str(W / f"masks_final/{j:04d}_d.png"), 0) > 127; dist = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
        u = np.zeros(a.shape, bool); no = 0
        for o, (m, p) in objs.items():
            if m.sum() > 300 and m.sum() < 60000 and dist[m].min() < 30: u |= m; no += 1
        if no: cv2.imwrite(str(O / f"{j:04d}.png"), u.astype(np.uint8) * 255); got += 1
    done.add(ci); json.dump({"done": sorted(done)}, open(prog, "w"))
    print(f"[F] clip {ci+1}/{len(CL)} frames {cs}-{ce-1}: {got} fin masks, {time.time()-t0:.0f}s", flush=True)
print("[F] done", flush=True)
