import sys, time, shutil
from pathlib import Path
import numpy as np, cv2
REPO = Path("/home/user/base_app"); sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
W,H=1080,1920
cache = REPO/".cache"; frames = cache/"sam_frames_column"
pred,_ = _build_predictor(Masking(max_num_objects=4, detector_batch=2), REPO, cache)
cdir = cache/"probe_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
(cdir/"00000.jpg").symlink_to(frames/"00000.jpg")
img = cv2.imread(str(frames/"00000.jpg")); tiles=[]
BOXCOL=[460/W,630/H,330/W,700/H]
tests=[("column",None),("column",BOXCOL),("object",BOXCOL),("stone",BOXCOL),("amphora",None),("fish",None)]
for text,box in tests:
    sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
    kw=dict(bounding_boxes=[box],bounding_box_labels=[1]) if box else {}
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":text,**kw})
    o=r["outputs"]; ids=list(o["out_obj_ids"]); pr=[round(float(p),2) for p in o.get("out_probs",[])]
    print("TEST",text,bool(box),"->",len(ids),pr,flush=True)
    vis=img.copy()
    for k,m in enumerate(o["out_binary_masks"]):
        m=np.asarray(m)>0
        if m.shape[0]!=H: m=cv2.resize(m.astype(np.uint8),(W,H))>0
        vis[m]=(0.45*vis[m]+0.55*np.array([(0,0,255),(0,255,0),(255,0,0),(0,255,255)][k%4])).astype(np.uint8)
        print("   id",ids[k],"area",int(m.sum()),cv2.boundingRect(m.astype(np.uint8)))
    tiles.append(cv2.resize(vis,(270,480)))
    pred.handle_request({"type":"close_session","session_id":sid})
cv2.imwrite("/tmp/claude-0/s/984077962206/scratchpad/probe3.jpg", np.hstack(tiles))
