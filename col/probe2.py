import sys, time, shutil, json
from pathlib import Path
import numpy as np, cv2
REPO = Path("/home/user/base_app"); sys.path.insert(0, str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
W,H=1080,1920
cache = REPO/".cache"; frames = cache/"sam_frames_column"
pred,_ = _build_predictor(Masking(max_num_objects=4, detector_batch=2), REPO, cache)
cdir = cache/"probe_chunk"; shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir()
[(cdir/f"{i:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg") for i in range(2)]
img = cv2.imread(str(frames/"00000.jpg"))
OBJS = json.load(open(REPO/"col/prompts.json"))
sid = pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
vis = img.copy(); cols={"1":(0,0,255),"2":(0,255,0),"3":(255,0,0)}
for oid,(pos,neg) in OBJS.items():
    pts=[[x/W,y/H] for x,y in pos+neg]; lab=[1]*len(pos)+[0]*len(neg)
    r = pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,"point_labels":lab,"obj_id":int(oid)})
    o=r["outputs"]; print("obj",oid,"->",{k:(getattr(v,"shape",v) if k!="out_binary_masks" else len(v)) for k,v in o.items()},flush=True)
res={}
for resp in pred.handle_stream_request({"type":"propagate_in_video","session_id":sid}):
    res[resp["frame_index"]]=resp["outputs"]
print("frames",sorted(res)); o=res[0]
for k,m in zip(o["out_obj_ids"],o["out_binary_masks"]):
    m=np.asarray(m)>0
    if m.shape[0]!=H: m=cv2.resize(m.astype(np.uint8),(W,H))>0
    print(" id",k,"area",int(m.sum()),"bbox",cv2.boundingRect(m.astype(np.uint8)))
    vis[m]=(0.45*vis[m]+0.55*np.array(cols[str(int(k))])).astype(np.uint8)
cv2.imwrite("/tmp/claude-0/s/984077962206/scratchpad/probe2.jpg", cv2.resize(vis,(540,960)))
