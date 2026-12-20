"""SAM 3.1 diver sub-part segmentation on every source frame (chunked, resumable).
Per chunk of source frames (diver bbox crop): one text-VG session per part (text prompt -> forward+backward propagation with the video
predictor).  The image backbone is memoised across the part sessions of a chunk (identical frames -> identical features), which makes
the 2nd..6th part ~40 % cheaper.  Raw masks -> work/parts_raw/{part}_{i:03d}.npz  (crop-level uint8 masks + probs + crop box).
usage: sam_parts.py [chunk_len=20] [first_chunk] [last_chunk]"""
import sys, json; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
W = REPO / "work"; O = W / "parts_raw"; O.mkdir(exist_ok=True)
# (name, text prompt, add_prompt threshold, detector threshold, max prompt-frame tries); small / low-contrast parts get a lower detector threshold
PARTS = [("fin", "fin", 0.5, 0.5, 3), ("skin", "skin", 0.5, 0.5, 3), ("hair", "hair", 0.5, 0.5, 3), ("shorts", "shorts", 0.5, 0.5, 3), ("mask", "snorkel mask", 0.3, 0.3, 2), ("watch", "wristwatch", 0.2, 0.2, 2)]
CL = int(sys.argv[1]) if len(sys.argv) > 1 else 20
meta = json.load(open(W / "interp_meta.json")); NS = 115
chunks = [(s, min(s + CL, NS)) for s in range(0, NS, CL)]
c0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0; c1 = int(sys.argv[3]) if len(sys.argv) > 3 else len(chunks) - 1

def chunk_box(a, b):
    ys0, ys1, xs0, xs1 = 9999, 0, 9999, 0
    for j, i0, i1, fr, _ in meta:
        if a <= i0 <= b:
            m = cv2.imread(str(W / f"masks_final/{j:04d}_d.png"), 0) > 127; ys, xs = np.nonzero(m)
            ys0, ys1, xs0, xs1 = min(ys0, ys.min()), max(ys1, ys.max()), min(xs0, xs.min()), max(xs1, xs.max())
    m = 50
    return max(xs0 - m, 0), max(ys0 - m, 0), min(xs1 + m, 1080), min(ys1 + m, 1920)

def install_cache(pred):
    bb = pred.model.detector.backbone; orig = bb.forward_image; C = {}
    def key(x):
        t = x if torch.is_tensor(x) else x.tensors
        return (tuple(t.shape), float(t.float().sum()), float(t.float()[..., ::97].sum()))
    def wrapped(samples, *a, **k):
        kk = key(samples)
        if kk in C: return dict(C[kk])
        out = orig(samples, *a, **k); C[kk] = dict(out); return out
    bb.forward_image = wrapped
    return C

def run_part(pred, d, n, txt, thr, tries=3):
    for pf in [n // 2, n // 4, (3 * n) // 4, 1, n - 2][:tries]:
        sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
        pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": pf, "text": txt, "output_prob_thresh": thr})
        out = {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "both"}):
            o = resp["outputs"]; probs = list(o.get("out_probs", [])) or [None] * len(o["out_obj_ids"])
            out[int(resp["frame_index"])] = {int(i): (np.squeeze(np.asarray(m) > 0), None if p is None else float(p)) for i, m, p in zip(o["out_obj_ids"], o["out_binary_masks"], probs)}
        pred.handle_request({"type": "close_session", "session_id": sid}); gc.collect()
        if any(len(v) for v in out.values()): return out, pf
    return out, -1

if __name__ == "__main__":
    pred = load_predictor(); CACHE_ = install_cache(pred)
    for ci in range(c0, c1 + 1):
        a, b = chunks[ci]; n = b - a
        todo = [p for p in PARTS if not (O / f"chunk{ci}_{p[0]}.done").exists()]
        if not todo: continue
        x0, y0, x1, y1 = chunk_box(a, b); d = W / "sam_tmp_PC"
        if d.exists(): shutil.rmtree(d)
        d.mkdir()
        for k in range(n):
            im = cv2.imread(str(W / f"frames_D/{a+k:04d}.png"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
            cv2.imwrite(str(d / f"{k:05d}.jpg"), np.clip(im / 257. + .5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[parts] chunk {ci} frames {a}-{b-1} crop {x0},{y0},{x1},{y1}", flush=True)
        for name, txt, thr, det, tries in todo:
            pred.model.score_threshold_detection = det; t0 = time.time(); out, pf = run_part(pred, d, n, txt, thr, tries)
            for k in range(n):
                objs = out.get(k, {}); ids = sorted(objs)
                M = np.stack([objs[o][0] for o in ids]).astype(np.uint8) if ids else np.zeros((0, y1 - y0, x1 - x0), np.uint8)
                np.savez_compressed(O / f"{name}_{a+k:03d}.npz", m=M, p=np.array([objs[o][1] if objs[o][1] is not None else -1 for o in ids], np.float32),
                                    ids=np.array(ids, np.int32), box=np.array([x0, y0, x1, y1], np.int32), pf=pf)
            (O / f"chunk{ci}_{name}.done").write_text("ok")
            nobj = [len(out.get(k, {})) for k in range(n)]
            print(f"[parts] chunk {ci} '{txt}': prompt frame {pf}, {time.time()-t0:.0f}s, objects per frame min/max {min(nobj)}/{max(nobj)}", flush=True)
        CACHE_.clear(); gc.collect()
    print("[parts] done", flush=True)
