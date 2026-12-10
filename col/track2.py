"""SAM 3.1 (CPU port) bidirectional tracking of the 6 extra background objects.
python col/track2.py fwd|bwd   (fwd: frames 150..453, bwd: frames 150..0).  Seeds at frame 150 are point hints;
every later chunk (48 frames, 6 overlap) is re-seeded from the previous chunk's mask (points + mask prompt).
The main column (refined mask) is carried as an anchor object so the text+box detector path can create the session.
Logs actual devices to col/device_log.txt."""
import sys, time, shutil, json
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as F
torch.set_grad_enabled(False)
REPO = Path("/home/user/base_app"); sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
W, H = 1080, 1920; C, O = 48, 6; STEP = C - O; SEED = 150
cache = REPO/".cache"; frames = cache/"sam_frames_column"; out = REPO/"col/masks2"; out.mkdir(exist_ok=True)
direction = sys.argv[1]; N = len(list(frames.glob("*.jpg")))
seq = list(range(SEED, N)) if direction == "fwd" else list(range(SEED, -1, -1))
NAMES = ["far_shaft", "far_plate", "block", "far_frag", "slab", "bowl"]
for n in NAMES: (out/n).mkdir(exist_ok=True)
FIRST = {
 "far_shaft": ([(655,60),(660,170),(650,280)], [(560,200),(780,200)]),
 "far_plate": ([(620,375),(580,370),(680,385)], [(500,375),(780,390),(640,470)]),
 "block":     ([(540,620),(500,615),(590,625)], [(540,540),(540,700)]),
 "far_frag":  ([(985,210),(975,180),(995,240)], [(900,210),(1060,210),(985,300)]),
 "slab":      ([(1050,785),(1065,770)], [(980,785),(1040,850),(1040,720)]),
 "bowl":      ([(605,1510),(600,1535),(615,1490)], [(520,1510),(700,1510),(605,1600)]),
}
MIN_AREA = 150
def loadp(path):
    m = cv2.imread(str(path), 0); return None if m is None else m.astype(np.float32)/255
def iou(a, b):
    a, b = a > .5, b > .5; u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum()/u) if u else 0.0
def prompts_from_mask(m, k):
    b = (m > .5).astype(np.uint8); x, y, w, h = cv2.boundingRect(b)
    px, py = int(.03*w), int(.03*h); x0, y0 = max(0, x-px), max(0, y-py)
    box = [x0, y0, min(W, x+w+px)-x0, min(H, y+h+py)-y0]
    er = cv2.erode(b, np.ones((5, 5), np.uint8)); ys, xs = np.nonzero(er)
    if len(xs) < k: ys, xs = np.nonzero(b)
    pts = np.float32(np.stack([xs, ys], 1)); cv2.setRNGSeed(1); k = min(k, len(pts))
    _, _, cen = cv2.kmeans(pts, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    pos = [tuple(map(int, pts[int(((pts - c)**2).sum(1).argmin())])) for c in cen]
    cx, cy = x + w//2, y + h//2; mx, my = int(.9*w) + 25, int(.9*h) + 25
    neg = [(cx-mx, cy), (cx+mx, cy), (cx, cy-my), (cx, cy+my)]
    neg = [(min(W-1, max(0, a)), min(H-1, max(0, c))) for a, c in neg]
    return box, pos, [(a, c) for a, c in neg if not b[c, a]]
def getm(o, k):
    m = np.asarray(o["out_binary_masks"][k]) > 0
    return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if m.shape[0] != H else m

pred, _ = _build_predictor(Masking(max_num_objects=10, detector_batch=2), REPO, cache); m = pred.model
dev = {"model_param_device": str(next(m.parameters()).device), "torch": torch.__version__, "cuda": torch.cuda.is_available(),
       "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
open(REPO/"col/device_log.txt", "a").write(json.dumps(dev) + "\n"); print(dev, flush=True)
logf = REPO/"col/track2_log.jsonl"
starts = list(range(0, len(seq) - O, STEP)); prevmask = {}   # name -> mask at current chunk start
for ci, ps in enumerate(starts):
    pe = min(ps + C, len(seq)); t0 = time.time(); f0 = seq[ps]; P = {}
    colm = loadp(REPO/"col/refined/column"/f"{f0:05d}.png")
    cbx, _, _ = prompts_from_mask(colm, 5)
    for n in NAMES:
        if ci == 0 and direction == "fwd": P[n] = (None, *FIRST[n])
        else:
            pr = prevmask.get(n) if ci else loadp(out/n/f"{f0:05d}.png")
            if pr is None and ci == 0: pr = loadp(out/n/f"{f0:05d}.png")
            if pr is not None and (pr > .5).sum() >= MIN_AREA: P[n] = prompts_from_mask(pr, 4); P[n] = (None, P[n][1], P[n][2]); prevmask_n = pr
    cdir = cache/"col_chunk2"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    for p in range(ps, pe): (cdir/f"{p-ps:05d}.jpg").symlink_to(frames/f"{seq[p]:05d}.jpg")
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column",
        "bounding_boxes":[[cbx[0]/W, cbx[1]/H, cbx[2]/W, cbx[3]/H]],"bounding_box_labels":[1]})
    o = r["outputs"]; ids0 = [int(i) for i in o["out_obj_ids"]]; assert ids0, f"chunk {ci}: anchor not detected"
    sc = [np.logical_and(getm(o, k), colm > .5).sum() / max(1, np.logical_or(getm(o, k), colm > .5).sum()) for k in range(len(ids0))]
    oid = {"__col": ids0[int(np.argmax(sc))]}
    for j, n in enumerate(NAMES):
        if n in P: oid[n] = 100 + j
    for n, (_, pos, neg) in P.items():
        pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":[[x/W, y/H] for x, y in pos + neg],
                             "point_labels":[1]*len(pos)+[0]*len(neg),"obj_id":oid[n]})
    st = pred._get_session(sid)["state"]; ids = list(oid.values())
    states = m._get_sam2_inference_states_by_obj_ids(st, ids)
    if ci > 0 or direction == "bwd":
        for n in P:
            pm = prevmask.get(n) if ci else loadp(out/n/f"{f0:05d}.png")
            tm = torch.from_numpy(cv2.resize((pm > .5).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA))[None]
            for s_ in states:
                if oid[n] in s_["obj_ids"]:
                    try: m.tracker.add_new_masks(s_, 0, [oid[n]], tm, reconditioning=True)
                    except Exception as e: print("maskprompt fail", n, repr(e)[:200], flush=True)
    for s_ in states: m.tracker.propagate_in_video_preflight(s_, run_mem_encoder=True)
    inv = {v: k for k, v in oid.items()}; A = {n: {} for n in P}; SC = {n: [] for n in P}
    devs = set()
    for p in range(ps, pe):
        m._prepare_backbone_feats(st, p - ps, False)
        oi, low, scr = m._propogate_tracker_one_frame_local_gpu(states, frame_idx=p - ps, reverse=False, run_mem_encoder=True)
        devs.add(str(low.device) if hasattr(low, "device") else str(low[0].device))
        for k, o_ in enumerate(oi):
            nm = inv[int(o_)]
            if nm == "__col": continue
            up = F.interpolate(low[k].float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            A[nm][p] = torch.sigmoid(up * 1.5).cpu().numpy().astype(np.float32); SC[nm].append(round(float(scr[k]), 1))
    pred.handle_request({"type":"close_session","session_id":sid})
    own = 0 if ci == 0 else O//2; rec = dict(chunk=ci, dir=direction, f0=f0, objs={}, devices=sorted(devs))
    for n in P:
        for p in range(ps, pe):
            if p - ps >= own and p in A[n]: cv2.imwrite(str(out/n/f"{seq[p]:05d}.png"), (A[n][p]*255 + .5).astype(np.uint8))
        rec["objs"][n] = dict(min_score=min(SC[n]) if SC[n] else None, area=[int((A[n][p] > .5).sum()) for p in (ps, (ps+pe)//2, pe-1) if p in A[n]])
    # next chunk's start mask = this chunk's mask at the position of next start
    nxt = ps + STEP; prevmask = {n: A[n][nxt] for n in P if nxt in A[n]}
    rec["secs"] = round(time.time()-t0); print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec)+"\n")
print("ALL_DONE", flush=True)
