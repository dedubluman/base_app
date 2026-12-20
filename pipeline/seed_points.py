"""Turn keyframe detections (seed_f37.pkl) into static-object point prompts (normalized xy)."""
import pickle, json, numpy as np, cv2
S = pickle.load(open('/home/user/base_app/work/seed_f37.pkl','rb'))
def mk(v,i): return (v['masks'][i] > 0).astype(np.uint8)
def interior(m, n=1):
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5); pts=[]
    for _ in range(n):
        y,x = np.unravel_index(np.argmax(dt), dt.shape); pts.append((x,y)); cv2.circle(dt,(x,y),max(3,int(dt[y,x]*1.6)),0,-1)
    return pts
def axis_points(m, fr=(0.2,0.5,0.8)):
    ys,xs = np.nonzero(m); P = np.stack([xs,ys],1).astype(np.float32); c=P.mean(0)
    u,s,vt = np.linalg.svd(P-c, full_matrices=False); ax = vt[0]; t = (P-c)@ax
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3); out=[]
    for f in fr:
        tt = np.quantile(t, f); sel = np.abs(t-tt) < 2.0
        idx = np.where(sel)[0]; j = idx[np.argmax(dt[ys[idx], xs[idx]])]; out.append((xs[j], ys[j]))
    return out
R = 288.0
def norm(p): return [float((p[0]+0.5)/R), float((p[1]+0.5)/R)]
seeds = {}
col = S['column']
# columns: order by x-centre: mid(c2) ~0.48, near(c1) ~0.5 (lower), right(c0) ~0.89
def cy(b): return (b[1]+b[3])/2
order = sorted(range(len(col['q'])), key=lambda i: cy(col['boxes'][i]))   # top->bottom: mid, right, near
names = {}
for i in range(len(col['q'])):
    b = col['boxes'][i]; cx=(b[0]+b[2])/2
    names[i] = 'col_right' if cx>0.7 else ('col_mid' if cy(b)<0.5 else 'col_near')
oid = 101
for i,nm in names.items():
    m = mk(col,i); pts = axis_points(m) + interior(m,1)
    seeds[nm] = dict(obj_id=oid, cls='columns', points=[norm(p) for p in pts], labels=[1]*len(pts)); oid+=1
am = S['amph']
single = [i for i in range(len(am['q'])) if am['p'][i]>0.5][0]
seeds['amph_single'] = dict(obj_id=oid, cls='amphorae', points=[norm(p) for p in interior(mk(am,single),1)], labels=[1]); oid+=1
pile = [i for i in range(len(am['q'])) if am['boxes'][i][2]-am['boxes'][i][0] > 0.15 and am['boxes'][i][0]<0.2][0]
pts = interior(mk(am,pile),2)
for i in range(len(am['q'])):
    b = am['boxes'][i]
    if i!=pile and b[2]<0.3 and b[1]>0.69 and (b[2]-b[0])<0.08 and b[0]<0.2:     # individual amphorae in pile
        pts.append(((b[0]+b[2])/2*R-0.5, (b[1]+b[3])/2*R-0.5))
seeds['amph_pile'] = dict(obj_id=oid, cls='amphorae', points=[norm(p) for p in pts], labels=[1]*len(pts)); oid+=1
small = [i for i in range(len(am['q'])) if abs((am['boxes'][i][0]+am['boxes'][i][2])/2-0.335)<0.03 and am['boxes'][i][1]>0.78][0]
seeds['amph_small'] = dict(obj_id=oid, cls='amphorae', points=[norm(p) for p in interior(mk(am,small),1)], labels=[1]); oid+=1
json.dump(seeds, open('/home/user/base_app/work/seeds.json','w'), indent=1)
for k,v in seeds.items(): print(k, v['obj_id'], np.round(v['points'],3).tolist())
