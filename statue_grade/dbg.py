import sys, json, shutil
import numpy as np
sys.path.insert(0,"/home/user/base_app/statue_grade")
from samlib import *
P=json.load(open(W/"prompts_kf148.json")); pred=build_predictor(); relax_gates(pred); enable_tracker_only(pred)
d=W/"dbg"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
for k,f in enumerate(range(146,152)): (d/f"{k:05d}.jpg").symlink_to(W/"frames_jpg"/f"{f:05d}.jpg")
m=pred.model; print('MODELTYPE',type(m).__mro__[:3],flush=True); cls=[c for c in type(m).__mro__ if '_propogate_tracker_one_frame_local_gpu' in c.__dict__][0]; print('DEFINED IN',cls,flush=True); orig=cls.__dict__['_propogate_tracker_one_frame_local_gpu']
def wrap(*a,**k):
    r=orig(*a,**k); ids,lm,sc=r; k=dict(k); print("TRK",k.get('frame_idx'),k.get('reverse'),ids,[round(float(x),2) for x in sc],[float((x>0).sum()) for x in lm],flush=True); return r
setattr(cls,'_propogate_tracker_one_frame_local_gpu',wrap)
sid=start(pred,d); r=seed_frame(pred,sid,2,{k:P[k] for k in ("5","9")},0,0)
o=r["outputs"]; print("seed out",o["out_obj_ids"],[int(np.asarray(m).sum()) for m in o["out_binary_masks"]],np.asarray(o["out_binary_masks"]).shape)
out=propagate(pred,sid,start_frame_index=2,propagation_direction="both",force_tracker_propagation=True)
for f,o in sorted(out.items()): print("frame",f,list(o["out_obj_ids"]),[int(np.asarray(m).sum()) for m in o["out_binary_masks"]],np.asarray(o["out_binary_masks"]).dtype)
