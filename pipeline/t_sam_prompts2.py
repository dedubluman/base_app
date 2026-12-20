import sys, time
sys.path.insert(0,'/home/user/base_app/pipeline')
import sam_cpu, torch, numpy as np
pred = sam_cpu.load('video', fp32=True)
m = pred.model
m.score_threshold_detection = 0.05; m.new_det_thresh = 0.3; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d = '/home/user/base_app/work/sam_frames/f30'
for text in sys.argv[1:]:
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,'text':text})
    D = sam_cpu.det()[0]; p = D['probs'].reshape(-1); o = np.argsort(-p)[:6]
    print(f'"{text}" top probs', p[o].round(3), 'n>0.1:', int((p>0.1).sum()), flush=True)
    for q in o[:4]:
        if p[q] > 0.1:
            b = D['boxes'].reshape(-1,4)[q]; print('    q',q,'p',round(float(p[q]),3),'box(norm xyxy)',b.round(3), 'mask shape', D['masks'].reshape(-1,*D['masks'].shape[-2:])[q].shape, flush=True)
    pred.handle_request({'type':'close_session','session_id':sid})
