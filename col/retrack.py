"""RETRACK variant: chunk starts are initialised with the previous mask as a direct mask prompt.
SAM 3.1 (CPU port): multi-object tracking with the multiplex tracker's memory propagation.
Objects: column (text+box exemplar), sculptures / fallen amphora / amphora pile (point prompts).
Chunks of 48 frames (6 overlap) bound the ~100 MB/frame feature cache; each chunk is re-prompted from the
previous chunk's masks (box+points) and the overlap IoU is logged as a drift metric.
Output: col/masks/<name>/NNNNN.png (soft alpha = sigmoid of upsampled tracker logits)."""
import sys, time, shutil, json
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as F
torch.set_grad_enabled(False)
REPO = Path("/home/user/base_app"); sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
W, H = 1080, 1920
C, O = 48, 6; STEP = C - O
cache = REPO/".cache"; frames = cache/"sam_frames_column"
out = REPO/"col/masks"; out.mkdir(exist_ok=True)
logf = REPO/"col/track_log.jsonl"
N = len(list(frames.glob("*.jpg")))
starts = list(range(0, N - O, STEP))
NAMES = ["column", "sculpt_r", "sculpt_ul", "amph_l", "pile"]
for n in NAMES: (out/n).mkdir(exist_ok=True)
FIRST_BOX = [460, 630, 332, 701]
FIRST = {
 "column":   ([(600,730),(600,1000),(590,1150),(520,1235),(700,1215)], [(400,500),(860,1100),(200,1000),(640,1450)]),
 "sculpt_r": ([(850,790),(900,850),(870,740)], [(750,760),(1010,700),(800,950)]),
 "sculpt_ul":([(440,400),(520,420),(470,440)], [(350,300),(600,380),(480,520)]),
 "amph_l":   ([(200,1500),(270,1480),(180,1540)], [(80,1450),(380,1600),(230,1380)]),
 "pile":     ([(900,1500),(850,1700),(1000,1650),(900,1850),(1040,1450),(730,1740),(820,1790)], [(640,1550),(600,1700),(700,1500)]),
}
MIN_AREA = 400

def load(n, i):
    m = cv2.imread(str(out/n/f"{i:05d}.png"), 0); return None if m is None else m.astype(np.float32)/255
def iou(a, b):
    a, b = a > .5, b > .5; u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum()/u) if u else 0.0
def prompts_from_mask(m, k):
    b = (m > .5).astype(np.uint8); x, y, w, h = cv2.boundingRect(b)
    px, py = int(.03*w), int(.03*h)
    x0, y0 = max(0, x-px), max(0, y-py); box = [x0, y0, min(W, x+w+px)-x0, min(H, y+h+py)-y0]
    er = cv2.erode(b, np.ones((9, 9), np.uint8)); ys, xs = np.nonzero(er)
    if len(xs) < k: ys, xs = np.nonzero(b)
    pts = np.float32(np.stack([xs, ys], 1)); cv2.setRNGSeed(1)
    _, _, cen = cv2.kmeans(pts, min(k, len(pts)), None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    pos = []
    for c in cen:  # snap every centre to the nearest mask pixel so each positive point lies on the object
        d = ((pts - c)**2).sum(1); pos.append(tuple(map(int, pts[int(d.argmin())])))
    cx, cy = x + w//2, y + h//2; mx, my = int(.8*w) + 20, int(.8*h) + 20
    neg = [(cx - mx, cy), (cx + mx, cy), (cx, cy - my), (cx, cy + my)]
    neg = [(min(W-1, max(0, a)), min(H-1, max(0, c))) for a, c in neg]
    neg = [(a, c) for a, c in neg if not b[c, a]]
    return box, pos, neg

def getm(o, k):
    m = np.asarray(o["out_binary_masks"][k]) > 0
    return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if m.shape[0] != H else m

pred, _ = _build_predictor(Masking(max_num_objects=8, detector_batch=2), REPO, cache)
m = pred.model
ONLY = [int(a) for a in sys.argv[1:]]
done = [c for c in range(len(starts)) if c not in ONLY]
logf = REPO/"col/retrack_log.jsonl"
for ci, cs in enumerate(starts):
    if ci in done: continue
    ce = min(cs + C, N); t0 = time.time()
    P = {}  # name -> (box,pos,neg)
    for n in NAMES:
        if ci == 0:
            P[n] = (FIRST_BOX if n == "column" else None, *FIRST[n])
        else:
            pr = load(n, cs)
            if pr is not None and (pr > .5).sum() >= MIN_AREA:
                bx, pos, neg = prompts_from_mask(pr, 7 if n == "pile" else 5); P[n] = (bx, pos, neg)
    assert "column" in P, f"column lost before chunk {ci}"
    cdir = cache/"col_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    for i in range(cs, ce): (cdir/f"{i-cs:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    bx = P["column"][0]
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column",
        "bounding_boxes":[[bx[0]/W, bx[1]/H, bx[2]/W, bx[3]/H]],"bounding_box_labels":[1]})
    o = r["outputs"]; ids0 = [int(i) for i in o["out_obj_ids"]]; assert ids0, f"chunk {ci}: column not detected"
    ref = (load("column", cs) > .5) if ci else None
    bm = np.zeros((H, W), bool); bm[bx[1]:bx[1]+bx[3], bx[0]:bx[0]+bx[2]] = True
    sc = [(np.logical_and(getm(o, k), ref).sum() / max(1, np.logical_or(getm(o, k), ref).sum())) if ref is not None
          else np.logical_and(getm(o, k), bm).sum() for k in range(len(ids0))]
    oid = {"column": ids0[int(np.argmax(sc))]}
    for j, n in enumerate(NAMES[1:]):
        if n in P: oid[n] = 100 + j
    for n, (_, pos, neg) in P.items():
        pts = [[x/W, y/H] for x, y in pos + neg]
        r2 = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,
            "point_labels":[1]*len(pos)+[0]*len(neg),"obj_id":oid[n]})
    st = pred._get_session(sid)["state"]; ids = [oid[n] for n in P]
    states = m._get_sam2_inference_states_by_obj_ids(st, ids)
    if ci > 0:
        for n in P:
            pm = load(n, cs)
            tm = torch.from_numpy(cv2.resize((pm > .5).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA))[None]
            for s_ in states:
                if oid[n] in s_["obj_ids"]:
                    try: m.tracker.add_new_masks(s_, 0, [oid[n]], tm, reconditioning=True)
                    except Exception as e: print("maskprompt fail", n, repr(e)[:200], flush=True)
    for s_ in states: m.tracker.propagate_in_video_preflight(s_, run_mem_encoder=True)
    inv = {v: k for k, v in oid.items()}
    A = {n: {} for n in P}; SC = {n: [] for n in P}
    for f in range(cs, ce):
        m._prepare_backbone_feats(st, f - cs, False)
        oi, low, scr = m._propogate_tracker_one_frame_local_gpu(states, frame_idx=f - cs, reverse=False, run_mem_encoder=True)
        for k, o_ in enumerate(oi):
            up = F.interpolate(low[k].float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            A[inv[int(o_)]][f] = torch.sigmoid(up * 1.5).cpu().numpy().astype(np.float32); SC[inv[int(o_)]].append(round(float(scr[k]), 1))
    pred.handle_request({"type":"close_session","session_id":sid})
    own_from = cs if ci == 0 else cs + O//2; rec = dict(chunk=ci, start=cs, end=ce-1, objs={})
    for n in P:
        ious = []
        for f in range(cs, ce):
            old = load(n, f)
            if old is not None: ious.append(round(iou(old, A[n][f]), 3))
            if f >= own_from or old is None: cv2.imwrite(str(out/n/f"{f:05d}.png"), (A[n][f]*255 + .5).astype(np.uint8))
        rec["objs"][n] = dict(overlap_iou_min=min(ious) if ious else None, min_score=min(SC[n]) if SC[n] else None,
                              area=[int((A[n][f] > .5).sum()) for f in (cs, (cs+ce)//2, ce-1)])
    rec["secs"] = round(time.time()-t0)
    print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec)+"\n")
    done.append(ci)
print("ALL_DONE", flush=True)
