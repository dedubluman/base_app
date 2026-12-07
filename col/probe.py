import sys, time, shutil
from pathlib import Path
import numpy as np, cv2
REPO = Path("/home/user/base_app"); sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
cache = REPO/".cache"; frames = cache/"sam_frames_column"
cfg = Masking(max_num_objects=4, detector_batch=2)
pred,_ = _build_predictor(cfg, REPO, cache)
cdir = cache/"probe_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
for i in range(1): (cdir/f"{i:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
img = cv2.imread(str(frames/"00000.jpg")); out=[]
for prompt in sys.argv[1:]:
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    t=time.time()
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":prompt})
    o = r["outputs"]; ids=list(o["out_obj_ids"]); pr=list(o.get("out_probs",[]))
    print(f"PROMPT {prompt!r}: {len(ids)} obj, probs={[round(float(p),2) for p in pr]} {time.time()-t:.0f}s", flush=True)
    vis = img.copy()
    cols=[(0,0,255),(0,255,0),(255,0,0),(0,255,255)]
    for k,m in enumerate(o["out_binary_masks"]):
        m=np.asarray(m)>0
        if m.shape[0]!=img.shape[0]: m=cv2.resize(m.astype(np.uint8),(img.shape[1],img.shape[0]))>0
        vis[m]=(0.5*vis[m]+0.5*np.array(cols[k%4])).astype(np.uint8)
        print("  obj",ids[k],"area",int(m.sum()))
    out.append(cv2.resize(vis,(360,640)))
    pred.handle_request({"type":"close_session","session_id":sid})
cv2.imwrite("/tmp/claude-0/s/984077962206/scratchpad/probe.jpg", np.hstack(out))
