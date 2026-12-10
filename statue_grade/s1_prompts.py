import sys, time, json, shutil
import numpy as np, cv2
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor()
d=W/"one_148"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
shutil.copy(W/"frames_jpg/00148.jpg", d/"00000.jpg")
sid=start(pred,d)
res={}
for txt in ["horse statue","horse","sculpture","bronze statue","statue","horse sculpture","chariot"]:
    pred.handle_request({"type":"reset_session","session_id":sid})
    t=time.time()
    o=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":txt})["outputs"]
    ids=[int(i) for i in o["out_obj_ids"]]; pr=[round(float(p),3) for p in o.get("out_probs",[])]
    m=np.asarray(o["out_binary_masks"])
    areas=[int(x.sum()) for x in m]
    res[txt]=dict(ids=ids,probs=pr,areas=areas,sec=round(time.time()-t,1))
    print(txt, res[txt], flush=True)
    if len(ids):
        np.savez_compressed(W/f"prompt_{txt.replace(' ','_')}.npz", ids=ids, masks=m)
json.dump(res,open(W/"prompt_probe.json","w"),indent=1)
