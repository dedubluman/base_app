import sys, time
sys.path.insert(0,'/home/user/base_app/pipeline')
import sam_cpu, torch, numpy as np
pred = sam_cpu.load('video', fp32=True)
m = pred.model
m.score_threshold_detection = 0.05; m.new_det_thresh = 0.3; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d = '/home/user/base_app/work/sam_frames/f30'
def run(name, **kw):
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    try:
        r = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,**kw})['outputs']
    except Exception as e:
        print(name,'ERR',repr(e)[:300]); pred.handle_request({'type':'close_session','session_id':sid}); return
    D = sam_cpu.det()[0]; p = D['probs'].reshape(-1); o = np.argsort(-p)[:8]
    print(f'{name}: top probs', p[o].round(3), flush=True)
    for q in o[:8]:
        if p[q] > 0.08: print('    q',q,'p',round(float(p[q]),3),'box',D['boxes'].reshape(-1,4)[q].round(3), flush=True)
    pred.handle_request({'type':'close_session','session_id':sid})
# single amphora exemplar (x0,y0,w,h normalized)
run('exemplar single amphora', bounding_boxes=[[0.400,0.612,0.040,0.072]], bounding_box_labels=[1])
run('text amphorae + exemplar', text='amphora', bounding_boxes=[[0.400,0.612,0.040,0.072]], bounding_box_labels=[1])
run('text "clay pots"', text='clay pots')
run('text "pottery"', text='pottery')
