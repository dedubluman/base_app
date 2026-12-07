"""SAM 3.1 (CPU port) column tracking: text 'column' + box exemplar, chunked with
re-prompting from the previous chunk's mask. Resumable. Output: col/masks/NNNNN.png"""
import sys, time, shutil, json
from pathlib import Path
import numpy as np, cv2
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
FIRST_BOX = [460, 630, 332, 701]  # x,y,w,h px on frame 0 (manual exemplar)

def load(i):
    m = cv2.imread(str(out/f"{i:05d}.png"), 0); return None if m is None else m > 127
def iou(a, b):
    u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum()/u) if u else 0.0
def bbox_pad(m, pad=0.03):
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    px, py = int(pad*w), int(pad*h)
    x0, y0 = max(0, x-px), max(0, y-py); x1, y1 = min(W, x+w+px), min(H, y+h+py)
    return [x0, y0, x1-x0, y1-y0]

pred, _ = _build_predictor(Masking(max_num_objects=4, detector_batch=2), REPO, cache)
done = json.loads((out/"done.json").read_text()) if (out/"done.json").exists() else []
for ci, cs in enumerate(starts):
    if ci in done: continue
    ce = min(cs + C, N); t0 = time.time()
    if ci == 0: box = FIRST_BOX; prev_ref = None
    else:
        prev_ref = load(cs)
        assert prev_ref is not None and prev_ref.any(), f"no prior mask at frame {cs}"
        box = bbox_pad(prev_ref)
    cdir = cache/"col_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
    for i in range(cs, ce): (cdir/f"{i-cs:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    nb = [box[0]/W, box[1]/H, box[2]/W, box[3]/H]
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column",
                             "bounding_boxes":[nb],"bounding_box_labels":[1]})
    res = {}
    for resp in pred.handle_stream_request({"type":"propagate_in_video","session_id":sid}):
        res[cs + int(resp["frame_index"])] = resp["outputs"]
    pred.handle_request({"type":"close_session","session_id":sid})
    # choose the object id that best matches the exemplar region on the first frame
    ref = prev_ref if prev_ref is not None else None
    def getm(o, k):
        m = np.asarray(o["out_binary_masks"][k]) > 0
        return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if m.shape[0] != H else m
    o0 = res[cs]; ids0 = list(o0["out_obj_ids"])
    assert ids0, f"chunk {ci}: detector found nothing on first frame"
    if ref is None:
        bm = np.zeros((H, W), bool); bm[box[1]:box[1]+box[3], box[0]:box[0]+box[2]] = True
        sc = [np.logical_and(getm(o0, k), bm).sum() for k in range(len(ids0))]
    else: sc = [iou(getm(o0, k), ref) for k in range(len(ids0))]
    pick = int(ids0[int(np.argmax(sc))]); own_from = cs if ci == 0 else cs + O//2
    ious, probs = [], []
    for f in range(cs, ce):
        o = res.get(f)
        if o is None: continue
        ids = list(o["out_obj_ids"]); m = getm(o, ids.index(pick)) if pick in ids else np.zeros((H, W), bool)
        pr = list(o.get("out_probs", [])); probs.append(round(float(pr[ids.index(pick)]), 3) if pick in ids and pr else None)
        old = load(f)
        if old is not None: ious.append(round(iou(old, m), 4))
        if f >= own_from or old is None: cv2.imwrite(str(out/f"{f:05d}.png"), (m*255).astype(np.uint8))
    rec = dict(chunk=ci, start=cs, end=ce-1, box=box, pick=pick, n_ids=len(ids0), overlap_iou=ious,
               min_prob=min([p for p in probs if p is not None], default=None), secs=round(time.time()-t0))
    print(json.dumps(rec), flush=True); open(logf, "a").write(json.dumps(rec)+"\n")
    done.append(ci); (out/"done.json").write_text(json.dumps(done))
print("ALL_DONE", flush=True)
