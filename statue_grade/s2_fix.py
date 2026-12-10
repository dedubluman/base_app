"""Step 2.6 correction pass. For each flagged run (a,b,objs): re-seed only the flagged objects on a clean neighbouring frame
(strategy fwd: frame a-1, propagate forward to b+1; bwd: frame b+1, propagate backward to a-1), re-propagate that span,
and replace those objects' masks inside [a,b]. usage: s2_fix.py SRC_DIR DST_DIR TRIAGE_JSON fwd|bwd"""
import sys, json, shutil, numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
SRC, DST, TRI, STRAT = sys.argv[1:5]; H, Wd, N = 1078, 1232, 324
P = json.load(open(W / "prompts_kf148.json"))
shutil.copytree(SRC, DST, dirs_exist_ok=True)
rd = lambda f: cv2.imread(f"{DST}/{f:05d}.png", 0)
def derive(f, only):
    lab = rd(f); allm = lab > 0
    far = ndi.distance_transform_edt(~allm) > 60; far[:50] = far[-50:] = False; far[:, :50] = far[:, -50:] = False
    ys, xs = np.nonzero(far); c = np.stack([xs, ys], 1); sel = [c[len(c) // 2]]
    for _ in range(5):
        d = np.min(np.linalg.norm(c[:, None] - np.array(sel)[None], axis=2), axis=1); sel.append(c[d.argmax()])
    neg = [[int(x), int(y)] for x, y in sel]; pos, cen = {}, {}
    for o in map(int, P):
        if (lab == o).sum() < 300: continue
        m = clean_mask(lab == o); d = ndi.distance_transform_edt(m); pts = []
        for _ in range(3):
            y, x = np.unravel_index(d.argmax(), d.shape)
            if d[y, x] < 4: break
            pts.append([int(x), int(y)]); yy, xx = np.ogrid[:H, :Wd]; d[(yy-y)**2 + (xx-x)**2 < (0.45*d[y, x] + 25)**2] = 0
        if pts: pos[o] = pts; cen[o] = np.array(np.nonzero(m)[::-1]).mean(1)
    out = {}
    for o in only:
        if o not in pos: continue
        oth = sorted([q for q in pos if q != o], key=lambda q: np.linalg.norm(cen[q] - cen[o]))[:2]
        out[str(o)] = dict(name=P[str(o)]["name"], pos=pos[o], neg=neg + [pos[q][0] for q in oth])
    return out
runs = json.load(open(TRI))["runs"]
pred = build_predictor(); relax_gates(pred); enable_tracker_only(pred); log = []
for a, b, objs in runs:
    g, e = max(0, a - 1), min(N - 1, b + 1)
    seed = g if STRAT == "fwd" else e   # blend: seed on b+1, propagate backward, crossfade with the existing (forward) result
    if STRAT == "fwd" and a == 0: seed = e; 
    prompts = derive(seed, objs)
    if not prompts: log.append((a, b, "no seed")); continue
    d = W / "fixchunk"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for f in range(g, e + 1): (d / f"{f - g:05d}.jpg").symlink_to(W / "frames_jpg" / f"{f:05d}.jpg")
    sid = start(pred, d); seed_frame(pred, sid, seed - g, prompts, 0, 0)
    out = propagate(pred, sid, start_frame_index=seed - g, propagation_direction="forward" if seed == g else "backward")
    pred.handle_request({"type": "close_session", "session_id": sid})
    for fi, o in out.items():
        f = g + fi
        if not (a <= f <= b): continue
        lab = rd(f)
        for oid, m in zip(o["out_obj_ids"], o["out_binary_masks"]):
            oid = int(oid)
            if oid in objs:
                if STRAT == "blend":
                    t = (f - a + 1) / (b - a + 2); soft = (1 - t) * (lab == oid) + t * np.asarray(m)
                    lab[lab == oid] = 0; lab[(soft > 0.5) & (lab == 0)] = oid
                else:
                    lab[lab == oid] = 0; lab[(np.asarray(m)) & (lab == 0)] = oid
        cv2.imwrite(f"{DST}/{f:05d}.png", lab)
    log.append((a, b, objs, "seed", seed)); print("fixed run", a, b, objs, "seed", seed, flush=True)
json.dump(log, open(W / f"fixlog_{STRAT}.json", "w"))
print("FIX DONE", flush=True)
