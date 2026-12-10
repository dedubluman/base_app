import sys, time, json, shutil, threading
import numpy as np, cv2, psutil
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
P=json.load(open(W/"prompts_kf148.json"))
pred=build_predictor(); relax_gates(pred)
proc=psutil.Process(); first,n,kf=140,20,8
res={"runs":[]}; masks={}
for short in (540,720,1078):
    d=W/f"bench_{short}"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    for k in range(n):
        im=cv2.imread(str(W/"frames_jpg"/f"{first+k:05d}.jpg"))
        if short!=1078: im=cv2.resize(im,None,fx=short/1078,fy=short/1078,interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d/f"{k:05d}.jpg"),im,[cv2.IMWRITE_JPEG_QUALITY,95])
    sid=start(pred,d); rss0=proc.memory_info().rss/2**30
    t=time.time(); seed_frame(pred,sid,kf,P,0,0); t_seed=time.time()-t
    t=time.time(); out=propagate(pred,sid,start_frame_index=kf); t_prop=time.time()-t
    rss1=proc.memory_info().rss/2**30
    ids=sorted({int(i) for o in out.values() for i in o["out_obj_ids"]})
    mk={f:{int(i):np.asarray(m) for i,m in zip(o["out_obj_ids"],o["out_binary_masks"])} for f,o in out.items()}
    masks[short]=mk
    pred.handle_request({"type":"close_session","session_id":sid})
    row=dict(short_side=short,seed_s=round(t_seed,1),propagate_s=round(t_prop,1),frames=len(out),sec_per_frame=round(t_prop/len(out),2),
             objects_tracked=ids,rss_before_gb=round(rss0,2),rss_after_gb=round(rss1,2),rss_growth_mb_per_frame=round((rss1-rss0)*1024/n))
    print(json.dumps(row),flush=True); res["runs"].append(row)
def iou(a,b):
    u=(a|b).sum(); return float((a&b).sum()/u) if u else 1.0
ref=masks[1078]; cmp={}
for short in (540,720):
    r={}
    for f in (kf,0,n-1):
        sc=[]
        for o,m in ref[f].items():
            mm=masks[short][f].get(o)
            if mm is None: sc.append(0.0); continue
            mm=cv2.resize(mm.astype(np.uint8),(m.shape[1],m.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            sc.append(iou(m,mm))
        r[f"frame_{first+f}"]={"mean_iou_vs_native":round(float(np.mean(sc)),4),"min_iou":round(float(np.min(sc)),4)}
    cmp[short]=r
res["iou_vs_native"]=cmp; print(json.dumps(cmp),flush=True)
json.dump(res,open(W/"bench2.json","w"),indent=1)
np.savez_compressed(W/"bench2_native_masks.npz",**{f"f{f}_o{o}":m for f,mm in ref.items() for o,m in mm.items()})
