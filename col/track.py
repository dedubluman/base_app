"""SAM 3.1 (CPU port) column tracking with the multiplex tracker's memory propagation.
Per chunk: text 'column' + box exemplar (frame 0 of chunk) -> object; refine with +/- points;
then run the SAM 3.1 tracker frame by frame. Chunks overlap; each chunk is re-prompted from the
previous chunk's mask (box + points) and the overlap IoU is logged as a drift metric.
Output: col/masks/NNNNN.png = soft alpha (sigmoid of upsampled tracker logits, 8-bit)
        col/masks/NNNNN.logit.npy not stored; tracker score logged."""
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
FIRST_BOX = [460, 630, 332, 701]
FIRST_POS = [(600, 730), (600, 1000), (590, 1150), (520, 1235), (700, 1215)]
FIRST_NEG = [(400, 500), (860, 1100), (200, 1000), (640, 1450)]

def load(i):
    m = cv2.imread(str(out/f"{i:05d}.png"), 0); return None if m is None else m.astype(np.float32)/255
def iou(a, b):
    a, b = a > .5, b > .5; u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum()/u) if u else 0.0
def prompts_from_mask(m):
    b = (m > .5).astype(np.uint8); x, y, w, h = cv2.boundingRect(b)
    px, py = int(.03*w), int(.03*h)
    box = [max(0, x-px), max(0, y-py), min(W, x+w+px)-max(0, x-px), min(H, y+h+py)-max(0, y-py)]
    er = cv2.erode(b, np.ones((15, 15), np.uint8)); ys, xs = np.nonzero(er)
    pos = []
    if len(xs) >= 5:
        pts = np.float32(np.stack([xs, ys], 1)); cv2.setRNGSeed(1)
        _, _, cen = cv2.kmeans(pts, 5, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
        pos = [tuple(map(int, c)) for c in cen]
        pos = [(px_, py_) for px_, py_ in pos if b[py_, px_]] or [tuple(map(int, pts[len(pts)//2]))]
    cx, cy = x + w//2, y + h//2; mx, my = int(.75*w), int(.75*h)
    neg = [(cx - mx, cy), (cx + mx, cy), (cx, cy - my), (cx, cy + my)]
    neg = [(min(W-1, max(0, a)), min(H-1, max(0, c))) for a, c in neg if not b[min(H-1, max(0, c)), min(W-1, max(0, a))]]
    return box, pos, neg

def getm(o, k):
    m = np.asarray(o["out_binary_masks"][k]) > 0
    return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if m.shape[0] != H else m

pred, _ = _build_predictor(Masking(max_num_objects=4, detector_batch=2), REPO, cache)
m = pred.model
done = json.loads((out/"done.json").read_text()) if (out/"done.json").exists() else []
for ci, cs in enumerate(starts):
    if ci in done: continue
    ce = min(cs + C, N); t0 = time.time()
    if ci == 0: box, pos, neg, prev_ref = FIRST_BOX, FIRST_POS, FIRST_NEG, None
    else:
        prev_ref = load(cs); assert prev_ref is not None and (prev_ref > .5).any(), f"no prior mask at {cs}"
        box, pos, neg = prompts_from_mask(prev_ref)
    cdir = cache/"col_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    for i in range(cs, ce): (cdir/f"{i-cs:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column",
        "bounding_boxes":[[box[0]/W, box[1]/H, box[2]/W, box[3]/H]],"bounding_box_labels":[1]})
    o = r["outputs"]; ids0 = [int(i) for i in o["out_obj_ids"]]; assert ids0, f"chunk {ci}: nothing detected"
    bm = np.zeros((H, W), bool); bm[box[1]:box[1]+box[3], box[0]:box[0]+box[2]] = True
    ref = (prev_ref > .5) if prev_ref is not None else None
    sc = [(np.logical_and(getm(o, k), ref).sum() / max(1, np.logical_or(getm(o, k), ref).sum())) if ref is not None
          else np.logical_and(getm(o, k), bm).sum() for k in range(len(ids0))]
    oid = ids0[int(np.argmax(sc))]
    pts = [[x/W, y/H] for x, y in pos + neg]
    r2 = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,
        "point_labels":[1]*len(pos)+[0]*len(neg),"obj_id":oid})
    o2 = r2["outputs"]; k2 = [int(i) for i in o2["out_obj_ids"]].index(oid); m0 = getm(o2, k2)
    st = pred._get_session(sid)["state"]
    states = m._get_sam2_inference_states_by_obj_ids(st, [oid])
    for s_ in states: m.tracker.propagate_in_video_preflight(s_, run_mem_encoder=True)
    alphas = {cs: m0.astype(np.float32)}; scores = {cs: 1.0}
    for f in range(cs + 1, ce):
        m._prepare_backbone_feats(st, f - cs, False)
        ids, low, scr = m._propogate_tracker_one_frame_local_gpu(states, frame_idx=f - cs, reverse=False, run_mem_encoder=True)
        up = F.interpolate(low[0].float()[None] if low[0].dim() == 3 else low[0].float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        alphas[f] = torch.sigmoid(up * 1.5).cpu().numpy().astype(np.float32); scores[f] = round(float(scr[0]), 2)
    pred.handle_request({"type":"close_session","session_id":sid})
    own_from = cs if ci == 0 else cs + O//2; ious = []
    for f in range(cs, ce):
        old = load(f)
        if old is not None: ious.append(round(iou(old, alphas[f]), 4))
        if f >= own_from or old is None: cv2.imwrite(str(out/f"{f:05d}.png"), (alphas[f]*255 + .5).astype(np.uint8))
    rec = dict(chunk=ci, start=cs, end=ce-1, box=box, n_ids=len(ids0), oid=oid, init_iou_prev=(round(iou(prev_ref, m0), 4) if prev_ref is not None else None),
               overlap_iou=ious, min_score=min(scores.values()), areas=[int((alphas[f] > .5).sum()) for f in (cs, (cs+ce)//2, ce-1)], secs=round(time.time()-t0))
    print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec)+"\n")
    done.append(ci); (out/"done.json").write_text(json.dumps(done))
print("ALL_DONE", flush=True)
