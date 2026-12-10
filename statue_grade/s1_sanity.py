import sys, time, json, shutil, glob
import numpy as np, cv2, torch
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor()
def show(tag,o):
    ids=[int(i) for i in o["out_obj_ids"]]; pr=[round(float(p),3) for p in o.get("out_probs",[])]
    m=np.asarray(o["out_binary_masks"]); print(tag,"ids",ids,"probs",pr,"areas",[int(x.sum()) for x in m],flush=True); return ids,m
# 1. sanity on SAM's own sample frames
src=sorted(glob.glob("/home/user/base_app/sam3/assets/videos/0001/*.jpg"))[:1]
d=W/"sanity"; shutil.rmtree(d,ignore_errors=True); d.mkdir(); shutil.copy(src[0], d/"00000.jpg")
sid=start(pred,d)
show("SANITY person (sample frame)", pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"person"})["outputs"])
pred.handle_request({"type":"close_session","session_id":sid})
# 2. reference frame, low thresholds + point prompt
d=W/"one_148"; sid=start(pred,d)
for th in (0.3,0.1,0.02):
    pred.handle_request({"type":"reset_session","session_id":sid})
    show(f"horse thr={th}", pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"horse","output_prob_thresh":th})["outputs"])
pred.handle_request({"type":"reset_session","session_id":sid})
h,w=1078,1232
pts=torch.tensor([[540/w,660/h]],dtype=torch.float32)
ids,m=show("POINT center horse", pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"points":pts,"point_labels":torch.tensor([1],dtype=torch.int32),"obj_id":1})["outputs"])
if len(ids): np.savez_compressed(W/"point_probe.npz",ids=ids,masks=m)
