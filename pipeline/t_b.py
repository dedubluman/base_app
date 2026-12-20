import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
import sam_cpu, numpy as np
pred = sam_cpu.load('video', fp32=True); m = pred.model
m.score_threshold_detection = 0.05; m.new_det_thresh = 0.3; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d = '/home/user/base_app/work/sam_frames/b37'
for text in ['freediver person','person','diver','man swimming underwater']:
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    r = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,'text':text})['outputs']
    D = sam_cpu.det()[0]; p = D['probs'].reshape(-1); o = np.argsort(-p)[:4]
    print(text, 'top probs', p[o].round(3), 'boxes', D['boxes'].reshape(-1,4)[o[:2]].round(2).tolist(), 'kept', [int(i) for i in r['out_obj_ids']], flush=True)
    pred.handle_request({'type':'close_session','session_id':sid})
