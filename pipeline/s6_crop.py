"""Step 6 planning: smooth 9:16 crop window (centre + zoom) in stabilised coordinates.
Constraints: whole diver (bbox) inside central 75% of the crop, crop inside the valid (non-border) region,
height in [2400, 3360], near-column capital and (if feasible) mid-column top in frame, smooth + velocity/accel limited."""
import sys
sys.path.insert(0,'/home/user/base_app/pipeline')
from common import *
from scipy.ndimage import gaussian_filter1d
HMIN, HMAX = 2400, 3360

def tbox(M, b):
    M = np.array(M); pts = np.array([[b[0],b[1],1],[b[2],b[1],1],[b[2],b[3],1],[b[0],b[3],1]],float).T
    q = M@pts; return [q[0].min(), q[1].min(), q[0].max(), q[1].max()]

def plan(stats, stab, central=0.75):
    n = len(stats); D=np.zeros((n,4)); NC=np.zeros((n,4)); MC=np.zeros((n,4))
    for i,s in enumerate(stats):
        M = stab['M'][i]; D[i]=tbox(M,s['bbox']); NC[i]=tbox(M,s['col_near_bbox']); MC[i]=tbox(M,s['col_mid_bbox'])
    valid = np.array(stab['valid'],float)
    dcx=(D[:,0]+D[:,2])/2; dcy=(D[:,1]+D[:,3])/2; dw=D[:,2]-D[:,0]; dh=D[:,3]-D[:,1]
    # zoom: as large as allowed (small h), but keep the diver inside the central 75% and context in frame
    h = np.full(n, 2480.0)
    need_h = np.maximum(dh/central, dw/central*16/9)+80
    h = np.maximum(h, need_h)
    # vertical centre: diver centre at 54% of the crop height; make sure mid-column top is inside if possible
    cy = dcy - (0.54-0.5)*h
    top_need = MC[:,1]-140                         # mid column capital top margin
    cy = np.minimum(cy, top_need + h/2)            # shift crop up to include it (if feasible)
    cx = dcx.copy()
    # smooth (centre and log-zoom), then enforce constraints, then smooth lightly again
    def sm(v,sg): return gaussian_filter1d(v,sg,mode='nearest')
    for _ in range(3):
        cx, cy, lh = sm(cx,5), sm(cy,5), sm(np.log(h),6)
        h = np.exp(lh)
        h = np.maximum(h, need_h*1.04)
        # diver inside central region -> adjust centre
        w = h*9/16
        lo_x = D[:,2]-(0.5+central/2)*w; hi_x = D[:,0]-(0.5-central/2)*w          # crop-left bounds -> cx range
        cx = np.clip(cx, lo_x + w/2, hi_x + w/2)
        lo_y = D[:,3]-(0.5+central/2)*h; hi_y = D[:,1]-(0.5-central/2)*h
        cy = np.clip(cy, lo_y + h/2, hi_y + h/2)
        # keep near-column capital region in frame (top 300 px of near column + margin)
        cy = np.clip(cy, NC[:,1]+300+120-h/2, None)
        # valid region (shrink h if needed, but never below HMIN)
        w = h*9/16
        cx = np.clip(cx, valid[:,0]+w/2+4, valid[:,2]-w/2-4); cy = np.clip(cy, valid[:,1]+h/2+4, valid[:,3]-h/2-4)
    h = np.clip(h, HMIN, HMAX)
    cx, cy, h = sm(cx,2.0), sm(cy,2.0), np.exp(sm(np.log(h),2.5))
    # velocity / acceleration limits
    def limit(v, vmax, amax):
        v=v.copy()
        for _ in range(50):
            d=np.diff(v); d=np.clip(d,-vmax,vmax)
            a=np.diff(d); a=np.clip(a,-amax,amax)
            d2=np.concatenate([[d[0]],d[0]+np.cumsum(a)]); v=np.concatenate([[v[0]],v[0]+np.cumsum(np.clip(d2,-vmax,vmax))])
        return v
    cx, cy = limit(cx,22,3.0), limit(cy,22,3.0); lh = limit(np.log(h),0.006,0.0008); h=np.exp(lh)
    w = h*9/16
    win = np.stack([cx-w/2, cy-h/2, w, h],1)
    chk = dict(
      diver_inside_central75=bool(np.all((D[:,0]>=win[:,0]+(0.5-central/2)*w-1)&(D[:,2]<=win[:,0]+(0.5+central/2)*w+1)&(D[:,1]>=win[:,1]+(0.5-central/2)*h-1)&(D[:,3]<=win[:,1]+(0.5+central/2)*h+1))),
      inside_valid=bool(np.all((win[:,0]>=valid[:,0])&(win[:,1]>=valid[:,1])&(win[:,0]+w<=valid[:,2])&(win[:,1]+h<=valid[:,3]))),
      h_range=[float(h.min()),float(h.max())], w_min=float(w.min()),
      mid_column_top_in_frame=bool(np.all(MC[:,1]>=win[:,1])), near_cap_in_frame=bool(np.all(NC[:,1]>=win[:,1])),
      max_step_px=[float(np.abs(np.diff(cx)).max()), float(np.abs(np.diff(cy)).max())], max_dlogh=float(np.abs(np.diff(np.log(h))).max()))
    return win, chk, D
