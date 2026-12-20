"""Automated per-frame mask QA. Flags: area jump (>8% vs a neighbour), flow-warped IoU < 0.90, split/stray blobs,
holes inside the diver, missing limb/fin/hand signature vs neighbours. Same checks (area/IoU) for static objects."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
MASKS = WORK/'masks'
def gsmall(i, s=0.25):
    return cv2.cvtColor(cv2.resize(load_dn(i),None,fx=s,fy=s,interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
def lab_small(i, s=0.25):
    l = cv2.imread(str(MASKS/'final'/f'lab_{i:03d}.png'), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(l,None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)

def run(tag):
    st = {s['frame']:s for s in load_json(MASKS/f'stats_{tag}.json')}
    n = len(st); flags = {i:[] for i in range(n)}
    G = [np.clip(gsmall(i)*255+.5,0,255).astype(np.uint8) for i in range(n)]
    L = [lab_small(i) for i in range(n)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ious = {}
    h,w = G[0].shape; yy,xx = np.mgrid[0:h,0:w].astype(np.float32)
    classes = {'diver':lambda l:l==1, 'col_near':lambda l:l==2,'col_mid':lambda l:l==3,'col_right':lambda l:l==4,'amphorae':lambda l:l>=5}
    for i in range(1,n):
        fl = dis.calc(G[i], G[i-1], None)
        for cn,fn in classes.items():
            pm = fn(L[i-1]).astype(np.float32); wp = cv2.remap(pm, xx+fl[...,0], yy+fl[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)>0.5
            cm = fn(L[i]); u = (wp|cm).sum(); iou = float((wp&cm).sum()/u) if u else 1.0
            ious[(cn,i)] = iou
            if iou < 0.90: flags[i].append(f'{cn}: flow-IoU {iou:.3f}')
    # area changes
    area = np.array([st[i]['diver_area'] for i in range(n)],float)
    hull = np.array([st[i].get('hull_area',0) for i in range(n)],float)
    bb = np.array([st[i]['bbox'] for i in range(n)],float); bw = bb[:,2]-bb[:,0]; bh = bb[:,3]-bb[:,1]
    for i in range(n):
        for j in (i-1,i+1):
            if 0<=j<n and abs(area[i]-area[j])/area[j] > 0.08: flags[i].append(f'diver area change {100*(area[i]/area[j]-1):+.1f}% vs frame {j}'); break
        s = st[i]
        if s.get('diver_src')=='A' or s.get('diver_B_iouA',1.0) < 0.55: flags[i].append(f'diver mask disagrees with independent full-frame pass (IoU {s.get("diver_B_iouA",0):.2f}) / no B mask')
        if s['diver_ncomp_raw']>1 or s['diver_stray_px']>0: flags[i].append(f'diver split/stray blobs (n={s["diver_ncomp_raw"]}, stray {s["diver_stray_px"]:.0f}px)')
        nb = [j for j in (i-2,i-1,i+1,i+2) if 0<=j<n]
        if s['diver_holes_big'] > 0: flags[i].append(f'diver holes: {s["diver_holes_big"]} spurious ({s["diver_hole_area"]} px) inside mask')
        for nm,v,tol in (('hull',hull,0.10),('bbox-w',bw,0.10),('bbox-h',bh,0.10)):
            med = np.median(v[nb]); 
            if med>0 and abs(v[i]-med)/med > tol: flags[i].append(f'limb/fin signature: {nm} {100*(v[i]/med-1):+.1f}% vs neighbours')
    for nm in ('col_near','col_mid','col_right'):
        a = np.array([st[i].get(nm+'_area',0) for i in range(n)],float)
        for i in range(n):
            for j in (i-1,i+1):
                if 0<=j<n and a[j]>0 and abs(a[i]-a[j])/a[j] > 0.08: flags[i].append(f'{nm} area change {100*(a[i]/a[j]-1):+.1f}% vs frame {j}'); break
    out = {i:f for i,f in flags.items() if f}
    save_json(MASKS/f'qa_{tag}.json', {str(k):v for k,v in out.items()})
    print(f'QA[{tag}]: {len(out)} flagged frames of {n}')
    for i,f in sorted(out.items()): print('  ', i, '; '.join(f))
    print('diver flow-IoU min/median:', min(v for (c,i),v in ious.items() if c=='diver'), np.median([v for (c,i),v in ious.items() if c=='diver']))
    return out
if __name__=='__main__': run(sys.argv[1])
