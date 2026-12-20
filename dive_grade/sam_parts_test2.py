"""Test 2: (a) dive-mask text prompt variants on one frame (add_prompt only), (b) multi-object POINT tracker seeded from the text masks of test 1: cost per frame + agreement with the text-VG results."""
import sys, json, pickle; sys.path.insert(0, "/home/user/base_app/dive_grade")
from samlib import *
from scipy import ndimage as ndi
W = REPO / "work"; d0 = pickle.load(open(W / "parts_test.pkl", "rb")); x0, y0, x1, y1 = d0["crop"]; J0, N, res = d0["J0"], d0["N"], d0["res"]
d = W / "sam_tmp_P"; assert len(list(d.glob("*.jpg"))) == N
H, Wd = y1 - y0, x1 - x0
def pts_from_mask(m, n, minr=4):
    m = m.copy(); out = []
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    for _ in range(n):
        if dt.max() < minr: break
        y, x = np.unravel_index(dt.argmax(), dt.shape); out.append((x, y)); r = max(dt[y, x] * 1.6, 6)
        yy, xx = np.ogrid[:dt.shape[0], :dt.shape[1]]; dt[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = 0
    return out
pred = load_predictor()
# (a) mask prompts
sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
MASKM = None
for txt in ["snorkel mask"]:
    t0 = time.time(); r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": N // 2, "text": txt})
    o = r["outputs"]; ms = [(int((np.asarray(m) > 0).sum()), round(float(p), 2)) for m, p in zip(o["out_binary_masks"], o.get("out_probs", []))]
    print(f"[mask?] '{txt}': {time.time()-t0:.0f}s objects {ms}", flush=True)
    if ms: MASKM = np.squeeze(np.asarray(o["out_binary_masks"][int(np.argmax([q[0] for q in ms]))]) > 0)
pred.handle_request({"type": "close_session", "session_id": sid})
# (b) points tracker
mid = N // 2; parts = {}
parts["hair"] = [res["hair"][mid][o][0] for o in res["hair"][mid]]
parts["shorts"] = [res["shorts"][mid][o][0] for o in res["shorts"][mid]]
parts["watch"] = [res["wristwatch"][mid][o][0] for o in res["wristwatch"][mid]]
parts["skin"] = [res["skin"][mid][o][0] for o in res["skin"][mid]]
if MASKM is not None: parts["mask"] = [MASKM]
objs = []  # (name, mask)
for k, ms in parts.items():
    for m in ms: objs.append((k, np.squeeze(m)))
allm = [m for _, m in objs]
sid = pred.handle_request({"type": "start_session", "resource_path": str(d)})["session_id"]
t0 = time.time()
pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": mid, "text": "fin"})
for oi, (name, m) in enumerate(objs):
    npos = {"skin": 8, "fin": 4, "shorts": 4, "hair": 3, "watch": 1, "mask": 3}[name]
    pos = pts_from_mask(m, npos, minr=2 if name == "watch" else 4)
    neg = []
    for oj, (n2, m2) in enumerate(objs):
        if oj != oi: neg += pts_from_mask(ndi.binary_erosion(m2, iterations=2) & ~m, 1, 2)
    bg = ~ndi.binary_dilation(np.any(allm, 0), iterations=25); neg += pts_from_mask(bg, 2, 6)
    P = np.array(pos + neg, np.float32) / np.array([Wd, H], np.float32); L = np.array([1] * len(pos) + [0] * len(neg), np.int32)
    pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": mid, "obj_id": oi + 11, "points": P, "point_labels": L, "clear_old_points": True})
print(f"[pts] {len(objs)} objects prompted in {time.time()-t0:.0f}s", flush=True)
out = {}
t0 = time.time()
for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid, "propagation_direction": "both", "start_frame_index": mid}):
    o = resp["outputs"]; out[int(resp["frame_index"])] = {int(i): np.asarray(m) > 0 for i, m in zip(o["out_obj_ids"], o["out_binary_masks"])}
print(f"[pts] propagate {time.time()-t0:.0f}s for {N} frames, objects per frame {[len(v) for v in out.values()]}", flush=True)
for fi in range(N):
    line = []
    for oi, (name, m0) in enumerate(objs):
        if name == "mask": continue
        if name not in res and name != "watch": continue
        ref = np.squeeze(res[{"watch": "wristwatch"}.get(name, name)][fi][list(res[{"watch": "wristwatch"}.get(name, name)][fi])[min(sum(1 for q in objs[:oi] if q[0] == name), len(res[{"watch": "wristwatch"}.get(name, name)][fi]) - 1)]][0])
        mm = np.squeeze(out.get(fi, {}).get(oi + 11, np.zeros_like(ref)))
        line.append(f"{name}:{(ref & mm).sum()/max((ref | mm).sum(),1):.2f}")
    print(f"[pts] frame {fi} IoU vs text-VG:", " ".join(line), flush=True)
pickle.dump({"objs": [n for n, _ in objs], "out": out}, open(W / "parts_test2.pkl", "wb"))
