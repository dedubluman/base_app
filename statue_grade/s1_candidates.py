import sys, shutil, json
import numpy as np, cv2
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor(); m=pred.model
m.score_threshold_detection=0.05; m.new_det_thresh=0.05; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d=W/"one_148"
sid=start(pred,d)
o=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":0,"text":"statue"})["outputs"]
ids=[int(i) for i in o["out_obj_ids"]]; ms=np.asarray(o["out_binary_masks"]); pr=[float(p) for p in o["out_probs"]]
print("ids",ids,"probs",[round(p,2) for p in pr],"areas",[int(x.sum()) for x in ms])
np.savez_compressed(W/"cand148.npz",ids=ids,masks=ms,probs=pr)
img=cv2.imread(str(W/"frames_png/00148.png")); ov=img.copy()
rng=np.random.RandomState(3)
for i,mk in zip(ids,ms):
    c=rng.randint(60,255,3).tolist(); ov[mk]=(0.45*ov[mk]+0.55*np.array(c)).astype(np.uint8)
    cs,_=cv2.findContours(mk.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov,cs,-1,c,2)
for i,mk in zip(ids,ms):
    ys,xs=np.nonzero(mk); cv2.putText(ov,str(i),(int(xs.mean())-12,int(ys.mean())+10),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),5); cv2.putText(ov,str(i),(int(xs.mean())-12,int(ys.mean())+10),cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,255,255),2)
# coordinate ticks for later point picking
for x in range(0,1232,200): cv2.putText(ov,str(x),(x+2,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1); cv2.line(ov,(x,0),(x,8),(255,255,0),1)
for y in range(0,1078,200): cv2.putText(ov,str(y),(2,y+14),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1); cv2.line(ov,(0,y),(8,y),(255,255,0),1)
cv2.imwrite(str(W/"cand148_overlay.jpg"),cv2.resize(ov,None,fx=0.75,fy=0.75,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,85])
