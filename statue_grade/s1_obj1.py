import sys, json
import numpy as np, cv2, torch
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
H,Wd=1078,1232
P=json.load(open(W/"prompts_kf148.json"))
print("obj1 prompt",P["1"])
pred=build_predictor(); m=pred.model
m.score_threshold_detection=0.05; m.new_det_thresh=0.05; m.masklet_confirmation_enable=False; m.hotstart_delay=0
sid=start(pred,W/"one_148")
def pts(pos,neg): 
    return (torch.tensor([[x/Wd,y/H] for x,y in pos+neg],dtype=torch.float32), torch.tensor([1]*len(pos)+[0]*len(neg),dtype=torch.int32))
def run(tag,**kw):
    pred.handle_request({"type":"reset_session","session_id":sid})
    r=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"obj_id":1,**kw})["outputs"]
    ids=[int(i) for i in r["out_obj_ids"]]; ms=np.asarray(r["out_binary_masks"])
    print(tag,"ids",ids,"areas",[int(x.sum()) for x in ms],flush=True)
    return ids,ms
pos=P["1"]["pos"]
p,l=pts(pos,[]); run("A pos only",points=p,point_labels=l)
p,l=pts(pos,[[1000,650],[900,850]]); run("B pos+2neg",points=p,point_labels=l)
p,l=pts([pos[1]],[]); run("C single pos (107,123)",points=p,point_labels=l)
p,l=pts([[60,110],[120,60],[170,170]],[]); run("D other pos",points=p,point_labels=l)
for nm,box in (("E box 0,0,230,250",[0,0,230,250]),):
    x,y,w,h=box
    ids,ms=run(nm,bounding_boxes=torch.tensor([[x/Wd,y/H,w/Wd,h/H]],dtype=torch.float32),bounding_box_labels=torch.tensor([1],dtype=torch.int32))
    if ids: np.save(W/"obj1_box.npy",ms[0])
