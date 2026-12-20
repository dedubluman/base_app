"""Re-prompt fin frames whose blade area changes >15 % vs neighbours (or a fin is missing): 5-frame clip around the frame, text 'fin' prompted on that frame
(and on its neighbours as alternatives); the candidate whose per-fin areas are closest to the neighbour median replaces the raw mask. log -> work/parts_fix.json"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
from scipy import ndimage as ndi
import parts_build as PB
from sam_parts import install_cache
W = REPO / "work"; O = W / "parts_raw"
fl = json.load(open(W / "parts_fin_flags.json")); frames = fl["frames"]; A = np.array(fl["areas"])
todo = [int(x) for x in os.environ["FIX_FRAMES"].split(",")] if os.environ.get("FIX_FRAMES") else frames
try: log = [r for r in json.load(open(W / "parts_fix.json")) if r["i"] not in todo]
except Exception: log = []
pred = load_predictor(); C = install_cache(pred)
def fin_areas(u):
    lab, n = ndi.label(u); sz = ndi.sum(u, lab, range(1, n + 1)) if n else np.array([])
    keep = [k + 1 for k in np.argsort(-sz)[:2] if sz[k] > 400]
    cx = sorted([(ndi.center_of_mass(u, lab, k)[1], float(sz[k - 1])) for k in keep])
    a = [s for _, s in cx[:2]] + [0.0] * (2 - len(cx[:2])); return a
for i in todo:
    nb = [x for x in range(max(i - 2, 0), min(i + 3, 115)) if x != i and x not in frames]
    if not nb: nb = [x for x in range(max(i - 3, 0), min(i + 4, 115)) if x != i]
    med = np.median(A[nb], 0); z = np.load(O / f"fin_{i:03d}.npz"); x0, y0, x1, y1 = [int(v) for v in z["box"]]
    lo, hi = max(i - 2, 0), min(i + 3, 115); n = hi - lo; d = W / "sam_tmp_PF"
    if d.exists(): shutil.rmtree(d)
    d.mkdir()
    for k in range(n):
        im = cv2.imread(str(W / f"frames_D/{lo+k:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
        cv2.imwrite(str(d / f"{k:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    old = fin_areas(PB.union("fin", i)[0]); best = (sum(abs(np.array(old) / np.maximum(med, 1) - 1)), None, old)
    c0 = i - lo
    for pf in [c0, max(c0 - 1, 0), min(c0 + 1, n - 1)]:
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": pf, "text": "fin", "output_prob_thresh": 0.4})
        out = {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "both"}):
            o = resp["outputs"]; probs = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
            out[int(resp["frame_index"])] = [(np.squeeze(np.asarray(m) > 0), p) for m, p in zip(o["out_binary_masks"], probs)]
        pred.handle_request({"type": "close_session", "session_id": sid}); gc.collect()
        objs = out.get(c0, [])
        if not objs: continue
        u = np.zeros((y1 - y0, x1 - x0), bool)
        for m, p in objs: u |= m
        full = np.zeros((1920, 1080), bool); full[y0:y1, x0:x1] = u
        new = fin_areas(full); err = sum(abs(np.array(new) / np.maximum(med, 1) - 1))
        if err < best[0]: best = (err, (np.stack([m for m, p in objs]).astype(np.uint8), np.array([p if p is not None else -1 for _, p in objs], np.float32)), new)
    ok = best[1] is not None
    if ok:
        os_ = O / f"fin_{i:03d}_old.npz"
        if not os_.exists(): shutil.copy(O / f"fin_{i:03d}.npz", os_)
        np.savez_compressed(O / f"fin_{i:03d}.npz", m=best[1][0], p=best[1][1], ids=np.arange(len(best[1][1]), dtype=np.int32), box=np.array([x0, y0, x1, y1], np.int32), pf=-2)
    log.append({"i": i, "old": [round(v) for v in old], "neigh_median": [round(float(v)) for v in med], "new": [round(v) for v in best[2]], "replaced": ok})
    print("[fix]", log[-1], flush=True)
    json.dump(log, open(W / "parts_fix.json", "w"))
CACHE_ = C; print("[fix] done", flush=True)
