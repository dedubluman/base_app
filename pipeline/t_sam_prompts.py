import sys, time
sys.path.insert(0,'/home/user/base_app/pipeline')
import sam_cpu, torch, numpy as np, cv2
pred = sam_cpu.load('video', fp32=True)
m = pred.model
m.score_threshold_detection = 0.2; m.new_det_thresh = 0.3; m.masklet_confirmation_enable=False; m.hotstart_delay=0
print('hotstart', m.hotstart_delay, 'confirm', m.masklet_confirmation_enable, flush=True)
d = '/home/user/base_app/work/sam_frames/f30'
for text in sys.argv[1:]:
    t=time.time()
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    r = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,'text':text,'output_prob_thresh':0.5})['outputs']
    ids=[int(i) for i in r['out_obj_ids']]; pr=[round(float(p),2) for p in r.get('out_probs',[])]
    print(f'"{text}" ->', 'n=',len(ids), 'time', round(time.time()-t,1), flush=True)
    for k,(i,mk) in enumerate(zip(ids, r['out_binary_masks'])):
        ys,xs = np.nonzero(mk); 
        print('   id',i,'prob',pr[k] if k<len(pr) else None,'area',int(mk.sum()),'bbox x',xs.min(),xs.max(),'y',ys.min(),ys.max(), flush=True)
    pred.handle_request({'type':'close_session','session_id':sid})
