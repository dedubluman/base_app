import sys, shutil
from pathlib import Path
import numpy as np, cv2
REPO=Path("/home/user/base_app"); sys.path.insert(0,str(REPO))
from shades.config import Masking
from shades.masking import _build_predictor
W,H=1080,1920; cache=REPO/".cache"; frames=cache/"sam_frames_column"
pred,_=_build_predictor(Masking(max_num_objects=4,detector_batch=2),REPO,cache)
cdir=cache/"dbg_chunk"; shutil.rmtree(cdir,ignore_errors=True); cdir.mkdir()
for i in range(8): (cdir/f"{i:05d}.jpg").symlink_to(frames/f"{i:05d}.jpg")
sid=pred.handle_request({"type":"start_session","resource_path":str(cdir)})["session_id"]
r=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"column","bounding_boxes":[[460/W,630/H,332/W,701/H]],"bounding_box_labels":[1]})
oid=int(list(r["outputs"]["out_obj_ids"])[0]); print("ADD",oid,flush=True)
pts=[[600/W,730/H],[600/W,1000/H],[590/W,1150/H],[520/W,1235/H],[400/W,500/H],[860/W,1100/H]]
r2=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,"point_labels":[1,1,1,1,0,0],"obj_id":oid})
o2=r2["outputs"]; print("REFINE",list(o2["out_obj_ids"]),[int((np.asarray(m)>0).sum()) for m in o2["out_binary_masks"]],flush=True)
import traceback, torch
torch.set_grad_enabled(False)
m=pred.model; st=pred._get_session(sid)["state"]
states=m._get_sam2_inference_states_by_obj_ids(st,[oid])
for s_ in states: m.tracker.propagate_in_video_preflight(s_, run_mem_encoder=True)
import time
for f in range(1,8):
    t=time.time()
    m._prepare_backbone_feats(st,f,False)
    ids,low,sc=m._propogate_tracker_one_frame_local_gpu(states,frame_idx=f,reverse=False,run_mem_encoder=True)
    vm=m._convert_low_res_mask_to_video_res(low[0],st)>0
    mm=vm[0].cpu().numpy().astype(np.uint8)
    print("TRK",f,ids,round(float(sc[0]),2),"area",int(mm.sum()),cv2.boundingRect(mm),f"{time.time()-t:.1f}s",flush=True)
print("DONE",flush=True)
