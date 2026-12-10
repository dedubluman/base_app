import sys, time, json, shutil, os
import numpy as np, cv2, psutil, torch
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
t0=time.time(); pred=build_predictor(); load_s=time.time()-t0
print(f"predictor+checkpoint load {load_s:.0f}s, RSS {psutil.Process().memory_info().rss/2**30:.1f} GB", flush=True)
first, n = 140, 20            # frames 140..159, contains reference frame 148
res = {"load_s": load_s, "runs": []}
for short in (540, 720, 1078):
    d = W/f"bench_{short}"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for k in range(n):
        im = cv2.imread(str(W/"frames_jpg"/f"{first+k:05d}.jpg"))
        if short != 1078:
            s = short/im.shape[0]; im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d/f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = im.shape[:2]
    t=time.time(); sid=start(pred,d); t_start=time.time()-t
    t=time.time()
    r=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":8,"text":"statue"})
    t_prompt=time.time()-t
    t=time.time(); out=propagate(pred,sid); t_prop=time.time()-t
    ids=sorted({int(i) for o in out.values() for i in o["out_obj_ids"]})
    areas={int(i):int(np.mean([ (np.asarray(o["out_binary_masks"])[list(o["out_obj_ids"]).index(i)]).sum() for o in out.values() if i in list(o["out_obj_ids"])])) for i in ids}
    pred.handle_request({"type":"close_session","session_id":sid})
    row=dict(short_side=short, size=[w,h], start_s=t_start, prompt_s=t_prompt, propagate_s=t_prop, frames=len(out),
             sec_per_frame=(t_prompt+t_prop)/n, objects=ids, mean_area_px=areas, rss_gb=psutil.Process().memory_info().rss/2**30)
    print(json.dumps(row), flush=True); res["runs"].append(row)
    json.dump(res, open(W/"bench.json","w"), indent=1)
