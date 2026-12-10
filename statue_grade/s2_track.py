"""Step 2: chunked, resumable SAM 3.1 tracking. One object id per statue for the whole clip.
Chunk 0 contains keyframe 148 (both directions); later chunks are seeded on their first (forward) or last (backward)
frame with point prompts derived from the previous chunk's masks on the overlap frame (add_mask is unsupported by multiplex)."""
import sys, json, time, gc
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
H, Wd, N = 1078, 1232, 324
MD = W / "masks_raw"; MD.mkdir(exist_ok=True)
PROG = W / "track_progress.json"
P = json.load(open(W / "prompts_kf148.json")); KF = 148
CHUNKS = [dict(name="C0", s=104, e=194, seed=148, dir="both"),
          dict(name="F1", s=186, e=232, seed=186, dir="forward"),
          dict(name="F2", s=224, e=270, seed=224, dir="forward"),
          dict(name="F3", s=262, e=308, seed=262, dir="forward"),
          dict(name="F4", s=300, e=324, seed=300, dir="forward"),
          dict(name="B1", s=66, e=112, seed=111, dir="backward"),
          dict(name="B2", s=24, e=70, seed=69, dir="backward"),
          dict(name="B3", s=0, e=32, seed=31, dir="backward")]
SRC = {"F1": "C0", "F2": "F1", "B1": "C0", "B2": "B1"}
def rd(f): 
    p = MD / f"{f:05d}.png"; return cv2.imread(str(p), 0) if p.exists() else None
def derive_prompts(f):
    lab = rd(f); allm = lab > 0
    far = ndi.distance_transform_edt(~allm) > 60; far[:50] = far[-50:] = False; far[:, :50] = far[:, -50:] = False
    ys, xs = np.nonzero(far); c = np.stack([xs, ys], 1); sel = [c[len(c) // 2]]
    for _ in range(5):
        d = np.min(np.linalg.norm(c[:, None] - np.array(sel)[None], axis=2), axis=1); sel.append(c[d.argmax()])
    neg = [[int(x), int(y)] for x, y in sel]
    pos, cen = {}, {}
    for o in map(int, P):
        m = clean_mask(lab == o) if (lab == o).sum() > 300 else None
        if m is None or m.sum() < 300: continue
        d = ndi.distance_transform_edt(m); pts = []
        for _ in range(3):
            y, x = np.unravel_index(d.argmax(), d.shape)
            if d[y, x] < 4: break
            pts.append([int(x), int(y)]); yy, xx = np.ogrid[:H, :Wd]; d[(yy - y) ** 2 + (xx - x) ** 2 < (0.45 * d[y, x] + 25) ** 2] = 0
        if pts: pos[o] = pts; cen[o] = np.array(np.nonzero(m)[::-1]).mean(1)
    out = {}
    for o, pp in pos.items():
        oth = sorted([q for q in pos if q != o], key=lambda q: np.linalg.norm(cen[q] - cen[o]))[:2]
        out[str(o)] = dict(name=P[str(o)]["name"], pos=pp, neg=neg + [pos[q][0] for q in oth])
    return out
prog = json.load(open(PROG)) if PROG.exists() else {"done": [], "log": []}
pred = None
for ch in CHUNKS:
    if ch["name"] in prog["done"]: continue
    if pred is None: pred = build_predictor(); relax_gates(pred); enable_tracker_only(pred)
    t0 = time.time(); s, e, seed = ch["s"], ch["e"], ch["seed"]
    d = W / f"chunk_{ch['name']}"; import shutil; shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for f in range(s, e): (d / f"{f - s:05d}.jpg").symlink_to(W / "frames_jpg" / f"{f:05d}.jpg")
    prompts = P if ch["name"] == "C0" else derive_prompts(seed)
    sid = start(pred, d); seed_frame(pred, sid, seed - s, prompts, 0, 0)
    out = propagate(pred, sid, start_frame_index=seed - s, propagation_direction=ch["dir"])
    pred.handle_request({"type": "close_session", "session_id": sid})
    new = 0
    for fi, o in sorted(out.items()):
        f = s + fi
        if (MD / f"{f:05d}.png").exists(): continue          # overlap: keep the earlier chunk's mask
        lab = np.zeros((H, Wd), np.uint8)
        for oid, m in zip(o["out_obj_ids"], o["out_binary_masks"]): lab[np.asarray(m)] = int(oid)
        cv2.imwrite(str(MD / f"{f:05d}.png"), lab); new += 1
    prog["done"].append(ch["name"])
    prog["log"].append(dict(chunk=ch["name"], frames=[s, e], seeded_objects=sorted(map(int, prompts)), new_frames=new, sec=round(time.time() - t0)))
    json.dump(prog, open(PROG, "w"), indent=1); print(prog["log"][-1], flush=True); sys.exit(0)  # one chunk per process: memory is released between chunks
print("ALL CHUNKS DONE", flush=True)
