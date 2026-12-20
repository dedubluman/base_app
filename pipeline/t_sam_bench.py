"""Benchmark: 1-frame 'image mode' sessions with 3 concepts, fp32 vs bf16."""
import sys, time, json
sys.path.insert(0,'/home/user/base_app/pipeline')
fp32 = sys.argv[1]=='fp32'
import sam_cpu, torch, numpy as np, psutil, os
t=time.time(); pred = sam_cpu.load('video', fp32=fp32); print('load', round(time.time()-t,1),'s', 'fp32' if fp32 else 'bf16', flush=True)
d = '/home/user/base_app/work/sam_frames/ref1'
for text in ['freediver person','stone column','amphora']:
    t=time.time()
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    r = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,'text':text})['outputs']
    ids = list(r['out_obj_ids']); pr = list(r.get('out_probs',[]))
    areas = [int(m.sum()) for m in r['out_binary_masks']]
    print(text,'->',ids, [round(float(p),2) for p in pr], areas, 'time', round(time.time()-t,1),'s RSS', round(psutil.Process().memory_info().rss/2**30,1),'GB', flush=True)
    st = sam_cpu.stash(); print('  stash frames', {k:{o:v.shape for o,v in d_.items()} for k,d_ in st.items()})
    pred.handle_request({'type':'close_session','session_id':sid})
