import sys, shutil
import numpy as np, torch
sys.path.insert(0, "/home/user/base_app/statue_grade")
from samlib import *
pred=build_predictor(); m=pred.model
d=W/"five_148"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
for k,i in enumerate(range(146,151)): shutil.copy(W/f"frames_jpg/{i:05d}.jpg", d/f"{k:05d}.jpg")
def run(tag, text, **kw):
    sid=start(pred,d)
    o=pred.handle_request({"type":"add_prompt","session_id":sid,"frame_index":2,"text":text})["outputs"]
    out=propagate(pred,sid)
    st=pred._all_inference_states[sid]
    state=st.get("state",st) if isinstance(st,dict) else st
    try: sc=dict(state["tracker_metadata"]["obj_id_to_score"])
    except Exception as e: sc=f"n/a {e}"
    per={f:[ (int(i),int(mm.sum())) for i,mm in zip(r["out_obj_ids"],np.asarray(r["out_binary_masks"]))] for f,r in sorted(out.items())}
    print(f"[{tag}] text={text!r} raw obj_id_to_score={sc}\n    per-frame (id,area): {per}",flush=True)
    pred.handle_request({"type":"close_session","session_id":sid})
    return per
m.score_threshold_detection=0.05; m.new_det_thresh=0.05
m.masklet_confirmation_enable=False; m.hotstart_delay=0
for t in ("horse","statue","bronze horse sculpture"): run("lowered gates",t)
