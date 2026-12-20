"""Pass A: SAM 3.1 video predictor on the full frame (1920x1680 JPEGs -> 1008 native input).
Text prompt 'freediver person' + point prompts (static columns / amphorae) on the chunk keyframe,
propagated both ways. Saves low-res mask LOGITS per frame/object."""
import sys, time, json, shutil, os
sys.path.insert(0,'/home/user/base_app/pipeline')
import numpy as np, torch, psutil
import sam_cpu
CHUNKS = {0:(0,28,13), 1:(23,52,37), 2:(47,75,61)}   # (first, end_excl, keyframe)
def run(chunk, outdir, mode='both', frames_src='/home/user/base_app/work/sam_frames/clip', text='freediver person', seeds=True, box=None, tag='A'):
    a,b,k = CHUNKS[chunk] if isinstance(chunk,int) else chunk
    outdir = f'{outdir}'; os.makedirs(outdir, exist_ok=True)
    cdir = f'/home/user/base_app/work/sam_frames/_chunk_{tag}'
    if os.path.exists(cdir): shutil.rmtree(cdir)
    os.makedirs(cdir)
    for i in range(a,b): os.symlink(f'{frames_src}/{i:05d}.jpg', f'{cdir}/{i-a:05d}.jpg')
    pred = sam_cpu.load('video', fp32=True, max_objects=10)
    m = pred.model; m.masklet_confirmation_enable=False; m.hotstart_delay=0
    proc = psutil.Process()
    sid = pred.handle_request({'type':'start_session','resource_path':cdir})['session_id']
    kl = k-a
    kw = dict(text=text)
    if box is not None: kw.update(bounding_boxes=[box], bounding_box_labels=[1])
    r = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':kl,**kw})['outputs']
    print('keyframe detections:', [int(i) for i in r['out_obj_ids']], [round(float(p),2) for p in r.get('out_probs',[])], flush=True)
    st = sam_cpu.stash(); st2 = sam_cpu.stash2()
    def collect(stream, store, tagname, nmax):
        t0=time.time(); n=0
        for resp in stream:
            fl = int(resp['frame_index']); n+=1
            lg = store.get(fl, {})
            ids = sorted(lg.keys())
            np.savez_compressed(f'{outdir}/{tagname}{fl+a:03d}.npz', all_ids=np.array(ids),
                logits=(np.stack([lg[o] for o in ids]).astype(np.float16) if ids else np.zeros((0,288,288),np.float16)),
                kept=np.array([int(i) for i in resp['outputs']['out_obj_ids']]),
                probs=np.array([float(p) for p in resp['outputs'].get('out_probs',[])]))
            if n%5==0: print(f'{tagname} frame {fl+a} ids={ids} n={n}/{nmax} {time.time()-t0:.0f}s RSS {proc.memory_info().rss/2**30:.1f}GB', flush=True)
        print(tagname,'pass done', round(time.time()-t0), 's', flush=True)
    # (1) full VG propagation (text concept) both ways
    if mode in ('both','vg'):
        collect(pred.handle_stream_request({'type':'propagate_in_video','session_id':sid,'start_frame_index':kl,'propagation_direction':'both'}), st, 'vg', b-a+1)
    # (2) static objects: point prompts on keyframe, SAM2-tracker partial propagation both ways
    if seeds and mode in ('both','pt'):
        S = seeds if isinstance(seeds, dict) else json.load(open('/home/user/base_app/work/seeds.json'))
        for nm,s_ in S.items():
            pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':kl,'points':torch.tensor(s_['points'],dtype=torch.float32),
                                 'point_labels':torch.tensor(s_['labels'],dtype=torch.int32),'obj_id':s_['obj_id']})
        last = pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':kl,'points':torch.tensor(s_['points'],dtype=torch.float32),
                                 'point_labels':torch.tensor(s_['labels'],dtype=torch.int32),'obj_id':s_['obj_id']})['outputs']
        np.savez_compressed(f'{outdir}/kf{k:03d}.npz', ids=np.array([int(i) for i in last['out_obj_ids']]), masks=np.packbits(np.asarray(last['out_binary_masks']).astype(bool), axis=-1), shape=np.array(last['out_binary_masks'].shape))
        collect(pred.handle_stream_request({'type':'propagate_in_video','session_id':sid,'start_frame_index':kl,'propagation_direction':'both'}), st2, 'pt', b-a+1)
    pred.handle_request({'type':'close_session','session_id':sid})
    print('chunk done', flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]), '/home/user/base_app/work/masks/A', mode=sys.argv[2] if len(sys.argv)>2 else 'both')
