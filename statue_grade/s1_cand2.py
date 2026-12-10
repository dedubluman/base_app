import sys, json
import numpy as np, cv2
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor(); m=pred.model
m.score_threshold_detection=0.03; m.new_det_thresh=0.03; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d=W/"one_148"; sid=start(pred,d); res={}
for txt in ["chariot","carriage","plank","wooden plank","base","statue base","plinth","metal plate","sculpture","horse","bronze","stone slab"]:
    pred.handle_request({"type":"reset_session","session_id":sid})
    o=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":txt})["outputs"]
    ids=[int(i) for i in o["out_obj_ids"]]; ms=np.asarray(o["out_binary_masks"]); pr=[float(p) for p in o["out_probs"]]
    print(txt, [(i,round(p,2),int(x.sum())) for i,p,x in zip(ids,pr,ms)],flush=True)
    if ids: np.savez_compressed(W/f"cand2_{txt.replace(' ','_')}.npz",ids=ids,masks=ms,probs=pr)
