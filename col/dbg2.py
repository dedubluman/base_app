import sys, shutil, time
from pathlib import Path
import numpy as np, cv2, torch
torch.set_grad_enabled(False)
REPO=Path("/home/user/base_app"); sys.path.insert(0,str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
import torch.nn.functional as F
W,H=1080,1920; cache=REPO/".cache"; frames=cache/"sam_frames_column"
pred,_=_build_predictor(Masking(max_num_objects=8,detector_batch=2),REPO,cache)
cdir=cache/"dbg_chunk"; shutil.rmtree(cdir,ignore_errors=True); cdir.mkdir()
for i in range(4): (cdir/f"{i:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
sid=pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
r=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column","bounding_boxes":[[460/W,630/H,332/W,701/H]],"bounding_box_labels":[1]})
oid=int(list(r["outputs"]["out_obj_ids"])[0])
def pts(pos,neg): return [[x/W,y/H] for x,y in pos+neg],[1]*len(pos)+[0]*len(neg)
OBJ={oid:([(600,730),(600,1000),(590,1150),(520,1235),(700,1215)],[(400,500),(860,1100),(200,1000),(640,1450)]),
 11:([(850,790),(900,850),(870,740)],[(750,760),(1010,700),(800,950)]),
 12:([(440,400),(520,420),(470,440)],[(350,300),(600,380),(480,520)]),
 13:([(200,1500),(270,1480),(180,1540)],[(80,1450),(380,1600),(230,1380)]),
 14:([(900,1500),(850,1700),(1000,1650),(900,1850),(1040,1450)],[(700,1650),(650,1900),(700,1500)])}
for o,(p,n) in OBJ.items():
    P,L=pts(p,n); rr=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":P,"point_labels":L,"obj_id":o})
    print("ADD",o,list(rr["outputs"]["out_obj_ids"]),flush=True)
m=pred.model; st=pred._get_session(sid)["state"]
ids=list(OBJ); states=m._get_sam2_inference_states_by_obj_ids(st,ids); print("nstates",len(states),flush=True)
for s_ in states: m.tracker.propagate_in_video_preflight(s_,run_mem_encoder=True)
cols={oid:(0,0,255),11:(0,255,0),12:(255,0,0),13:(0,255,255),14:(255,0,255)}
for f in range(0,4):
    t=time.time(); m._prepare_backbone_feats(st,f,False)
    oi,low,sc=m._propogate_tracker_one_frame_local_gpu(states,frame_idx=f,reverse=False,run_mem_encoder=True)
    vis=cv2.imread(str(frames/f"{f:05d}.jpg"))
    print("F",f,oi,[round(float(x),1) for x in sc],f"{time.time()-t:.1f}s",flush=True)
    for k,o in enumerate(oi):
        up=F.interpolate(low[k].float()[None,None],size=(H,W),mode="bilinear")[0,0]>0
        mm=up.cpu().numpy(); vis[mm]=(0.5*vis[mm]+0.5*np.array(cols[int(o)])).astype(np.uint8); print("  obj",o,"area",int(mm.sum()),flush=True)
    if f in (0,3): cv2.imwrite(f"/tmp/claude-0/s/984077962206/scratchpad/mo{f}.jpg",cv2.resize(vis,(540,960)))
