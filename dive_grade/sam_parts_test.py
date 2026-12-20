"""Feasibility test for SAM 3.1 part prompts on a diver crop: timing of consecutive text prompts in ONE session (feature reuse?) + part quality."""
import sys, json, pickle; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"
J0, N = int(sys.argv[1]) if len(sys.argv) > 1 else 190, 6
prompts = sys.argv[2].split(",") if len(sys.argv) > 2 else ["hair", "diving mask", "shorts", "fin", "wristwatch", "skin"]
a = cv2.imread(str(W / f"masks_final/{J0+N//2:04d}_d.png"), 0) > 127; ys, xs = np.nonzero(a); y0, y1, x0, x1 = max(ys.min() - 40, 0), min(ys.max() + 40, 1920), max(xs.min() - 40, 0), min(xs.max() + 40, 1080)
print("crop", x0, y0, x1, y1, flush=True)
d = W / "sam_tmp_P"
if d.exists(): shutil.rmtree(d)
d.mkdir()
for i in range(N):
    im = cv2.imread(str(W / f"frames_I/{J0+i:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
    cv2.imwrite(str(d / f"{i:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
pred = load_predictor(); res = {}
sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
for txt in prompts:
    t0 = time.time()
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": N // 2, "text": txt})
    out = {}
    for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "both"}):
        o = resp["outputs"]; probs = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
        out[int(resp["frame_index"])] = {int(i): (np.asarray(m) > 0, None if p is None else float(p)) for i, m, p in zip(o["out_obj_ids"], o["out_binary_masks"], probs)}
    mid = out.get(N // 2, {})
    print(f"[parts] '{txt}': {time.time()-t0:.0f}s for {N} frames; frames with output {len(out)}; mid-frame objects (area px, prob): {[(int(m.sum()), None if p is None else round(p, 2)) for m, p in mid.values()]}", flush=True)
    res[txt] = {fi: {o: (m, p) for o, (m, p) in objs.items()} for fi, objs in out.items()}
pickle.dump({"crop": (int(x0), int(y0), int(x1), int(y1)), "J0": J0, "N": N, "res": res}, open(W / "parts_test.pkl", "wb"))
print("[parts] done", flush=True)
