"""Run concept detection on a keyframe (image mode = 1-frame session) and dump candidates."""
import sys, time, pickle
sys.path.insert(0,'/home/user/base_app/pipeline')
import sam_cpu, torch, numpy as np, cv2
pred = sam_cpu.load('video', fp32=True)
m = pred.model
m.score_threshold_detection = 0.05; m.new_det_thresh = 0.3; m.masklet_confirmation_enable=False; m.hotstart_delay=0
d = '/home/user/base_app/work/sam_frames/f37'
out = {}
def run(name, **kw):
    sid = pred.handle_request({'type':'start_session','resource_path':d})['session_id']
    pred.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,**kw})
    D = sam_cpu.det()[0]
    p = D['probs'].reshape(-1); keep = np.where(p>0.07)[0]
    out[name] = dict(q=keep, p=p[keep], boxes=D['boxes'].reshape(-1,4)[keep], masks=D['masks'].reshape(-1,*D['masks'].shape[-2:])[keep])
    pred.handle_request({'type':'close_session','session_id':sid})
run('person', text='freediver person')
run('column', text='stone column')
run('amph', text='amphora', bounding_boxes=[[0.400,0.612,0.040,0.072]], bounding_box_labels=[1])
pickle.dump(out, open('/home/user/base_app/work/seed_f37.pkl','wb'))
# overlay
im = cv2.imread(d+'/00000.jpg'); H,W = im.shape[:2]; ov = im.copy()
cols = {'person':(0,255,0),'column':(0,200,255),'amph':(255,0,255)}
for k,v in out.items():
    for i in range(len(v['q'])):
        mk = cv2.resize((v['masks'][i]>0).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
        cs,_ = cv2.findContours(mk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov,cs,-1,cols[k],3)
        x0,y0,x1,y1 = v['boxes'][i]*[W,H,W,H]; cv2.putText(ov,f"{k[0]}{i}:{v['p'][i]:.2f}",(int(x0),int(y0)-6),cv2.FONT_HERSHEY_SIMPLEX,1.2,cols[k],3)
        print(k,i,'p',round(float(v['p'][i]),3),'box',v['boxes'][i].round(3),'area_lowres',int((v['masks'][i]>0).sum()))
cv2.imwrite('/home/user/base_app/work/seed_overlay.jpg', cv2.resize(ov,(1280,1120),interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY,88])
