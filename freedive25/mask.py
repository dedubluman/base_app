"""From SAM 3.1 answers (sam.py) to the masks of one picture: the diver without the mirror image under the surface, with shoes and snorkel, and a clean narrow edge."""
import numpy as np, cv2
PARTS = ("person", "shorts", "flipper", "hair", "snorkel", "hand")              # "flipper" finds the water shoes, "hair" the dark head and "hand" the far hand the person answer sometimes leaves out. "ocean floor" finds the whole seabed (own pass, full frame)

def crop_box(boxes, w, h, margin=.3):
    """hull of the boxes with room for feet and hands -> x0, y0, x1, y1"""
    B = np.atleast_2d(np.asarray(boxes, float)); x0, y0 = B[:, :2].min(0); x1, y1 = B[:, 2:].max(0); m = margin*np.array([x1-x0, y1-y0])/2; return [int(max(x0-m[0], 0)), int(max(y0-m[1], 0)), int(min(x1+m[0], w)), int(min(y1+m[1], h))]

def bbox(m):
    y, x = np.nonzero(m); return np.array([x.min(), y.min(), x.max()+1, y.max()+1])/288. if len(x) else np.zeros(4)

def iou(a, b): i = np.prod(np.clip(np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]), 0, None)); return i/max(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-i, 1e-6)

def diver(ans, want):
    """answers of the diver crop + the expected box (0..1 of the crop, from the neighbouring pictures moved by the tracked motion) -> soft mask 288x288, notes.
    The box decides more than the score: near the surface the best answer may contain the mirror image, or the mirror image may be a second, confident person"""
    want = np.asarray(want, float); P, M = ans["person"]; fit = [np.sqrt(p)*iou(bbox(m > .5), want)**2 for p, m in zip(P, M)]
    if not fit or max(fit) < .03: return np.zeros((288, 288), np.float32), dict(ok=False, scores=P.round(2).tolist())
    j = int(np.argmax(fit)); a = M[j].copy(); d = .05*(want[2:]-want[:2]); g = np.zeros((288, 288), bool); x0, y0, x1, y1 = (np.clip(np.r_[want[:2]-d, want[2:]+d], 0, 1)*288).round().astype(int); g[y0:y1, x0:x1] = True; add, hold = [], np.zeros((288, 288), bool)
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((2*r+1,)*2, np.uint8)) > 0
    for w, lim in (("person", .5), ("shorts", .5), ("flipper", .45), ("hair", .4), ("snorkel", .3), ("hand", .6)):       # what the person answer lost: a shoe behind foam, off to the side or cut off by the picture edge, a hand behind the head, the snorkel tip
        limbs = []
        for k, (p, m) in enumerate(zip(*ans[w])):
            q = m > .5
            if (w, k) == ("person", j) or p < lim or not (q & grow(a > .5, 8)).any(): continue
            if not (np.nonzero(q)[0].mean() > y0 if w in ("flipper", "hand") else (q & g).sum() > .9*q.sum()): continue      # shoes and hands may stick out of the box, never above it
            if w in ("flipper", "hand") and not any((q & u).sum() > .3*min(q.sum(), u.sum()) for u in limbs):                               # two feet and two hands: a third one is a mirror image or a stone
                if len(limbs) == 2: continue
                limbs.append(q)
            hold |= q
            if (q & ~(a > .5)).sum() > 8: a = np.maximum(a, m); add.append((w, round(float(p), 2), int((q & ~(M[j] > .5)).sum())))
    t = max(0, int((want[1]-.1*(want[3]-want[1]))*288)); low = a > .5; low[:t] = False; keep = np.zeros((288, 288), bool)
    for w in ("shorts", "flipper"):
        for p, m in zip(*ans[w]):
            if p > .6 and ((m > .5) & grow(low, 8)).any(): keep |= m > .5
    keep = grow(keep, 2); a[:t] *= keep[:t]                                                             # above the expected box only a shoe or the shorts right at the body stay: the rest is the mirror image
    hold = grow(hold, 2) | keep
    n, c, st, _ = cv2.connectedComponentsWithStats((a > .5).astype(np.uint8)); real = [i for i in range(1, n) if st[i, 4] >= .02*st[1:, 4].max() or (hold & (c == i)).sum() > .5*st[i, 4]]
    a[~grow(np.isin(c, real), 4)] = 0                                                                   # small islands SAM has no name for are crumbs in foam: they go, with everything half believed around them. A head behind a raised shoe stays
    return a, dict(ok=True, score=round(float(P[j]), 2), rank=j, fit=round(float(iou(bbox(M[j] > .5), want)), 2), added=add)

def seabed(ans, down):
    """answers of the whole picture -> soft seabed mask. The rocks also mirror in the surface: a second, weaker answer or a patch that does not reach down to the lower picture edge is that
    mirror image and stays out, or the surface flashes brown for a frame. down = the camera looks down on the rocks: everything counts there, with "rock" as a helper"""
    bed = np.zeros((288, 288), np.float32)
    for w, (P, M) in ans.items():
        for p, m in zip(P, M):
            if p > (max(.2, .6*P[0]) if w == "ocean floor" else .2): bed = np.maximum(bed, m)
    if down: return bed
    n, c = cv2.connectedComponents(cv2.erode((bed > .5).astype(np.uint8), np.ones((5, 5), np.uint8))); keep = np.isin(c, np.unique(c[250:])[1:] if c[250:].any() else np.unique(c)[1:])
    return bed*(cv2.dilate((keep & (c > 0)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)

def on_grid(m, cb, w=960, h=840, W=3840.):
    """a 288x288 mask of the crop cb (3840 px units) laid into the whole picture"""
    k = w/W; cb = np.asarray(cb, float); return cv2.warpAffine(m.astype(np.float32), np.float32([[(cb[2]-cb[0])/288*k, 0, cb[0]*k], [0, (cb[3]-cb[1])/288*k, cb[1]*k]]), (w, h), flags=cv2.INTER_LINEAR)

def spill(m, cb, bed):
    """share of the diver's mask (without its rim) that the separate seabed answer claims as well: 0 for a clean mask, .02-.08 when it ran over the rocks"""
    d = cv2.erode((on_grid(m, cb) > .5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; return float((d & (on_grid(bed, (0, 0, 3840, 3360)) > .5)).sum()/max(d.sum(), 1))

def ragged(m):
    """small islands and holes of a mask, and its outline measured against that of the smoothed mask. More than 2, or above 1.07: a limb in the shade has come apart (clean masks: 0-2, 1.03-1.06)"""
    b = (m > .5).astype(np.uint8); g = (cv2.GaussianBlur(b.astype(np.float32), (0, 0), 2) > .5).astype(np.uint8); c, d = [cv2.findContours(q, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0] for q in (b, g)]; n = lambda k: sum(cv2.arcLength(x, True) for x in k)
    return sum(cv2.contourArea(k) < 60 for k in c), n(c)/max(n(d), 1)
rough = lambda r: r[0] > 2 or r[1] > 1.07

def find(det, rgb, want, around, scale=1., bed=None, margins=(.3, .5, .9)):
    """one picture: rgb = whole source frame 0..1, want = expected box, around = boxes the crop has to hold (all in 3840 px units), scale = frame width/3840, bed = seabed answer of the whole picture
    -> dict(cb, diver, shorts, info). Asked again with another crop when the mask touches a side of the crop that is not the edge of the picture (something was cut off), when it runs over
    the seabed or when it is ragged; then the answer with the least spill that misses nothing the others agree on is taken"""
    h, w = rgb.shape[:2]; B = np.asarray([want, *around], float)*scale; me = B[0]; tries = []
    for margin in margins:
        cb = crop_box(B, w, h, margin); z = np.array([cb[2]-cb[0], cb[3]-cb[1]]*2); ans = det.ask(rgb[cb[1]:cb[3], cb[0]:cb[2]], PARTS); m, info = diver(ans, (me-np.array(cb[:2]*2))/z); b = m > .5; sh = np.zeros((288, 288), np.float32)
        cut = [n for n, side, out in (("left", b[:, :2], cb[0] > 0), ("top", b[:2], cb[1] > 0), ("right", b[:, -2:], cb[2] < w), ("bottom", b[-2:], cb[3] < h)) if out and side.sum() > 3]
        add = lambda a: [np.maximum(sh, q, out=sh) for p, q in zip(*a) if p > .4 and ((q > .5) & b).sum() > .6*(q > .5).sum()]
        if not add(ans["shorts"]) and b.any(): p, q = det.ask(rgb[cb[1]:cb[3], cb[0]:cb[2]], ["clothing"])["clothing"]; add((p[:1], q[:1]))      # wet, folded shorts: the plain word finds them, only its best answer counts (the rest is hair and mask). Without it they get the colour of skin for some pictures
        c = np.array(cb)/scale; r = ragged(m); tries.append(dict(cb=c, diver=m, shorts=sh, info=dict(info, cut=cut, margin=margin, spill=round(spill(m, c, bed), 3) if bed is not None else 0., ragged=(r[0], round(r[1], 3)))))
        if info["ok"] and not cut and tries[-1]["info"]["spill"] < .01 and not rough(r): return tries[-1]
    M = [on_grid(t["diver"], t["cb"]) > .5 for t in tries]; most = np.sum(M, 0) > len(M)/2; fit = max(t["info"].get("fit", 0) for t in tries)
    if bed is not None: most &= on_grid(bed, (0, 0, 3840, 3360)) < .5
    cost = [5*(not t["info"]["ok"])+bool(t["info"]["cut"])+2*t["info"]["spill"]+(most & ~m).sum()/max(most.sum(), 1)+.5*(fit-t["info"].get("fit", 0))+min(.02*t["info"]["ragged"][0]+2*max(t["info"]["ragged"][1]-1.05, 0), .3) for t, m in zip(tries, M)]; o = tries[int(np.argmin(cost))]; o["info"]["tries"] = np.round(cost, 3).tolist(); return o

def edge(m, q):
    """m: soft SAM mask resampled to the output picture (cubic), q: size of one mask pixel there -> alpha with a 2-3 px edge, 1 inside and 0 outside of a narrow band around the
    50 % contour: a shoe SAM is only 60 % (or 40 %) sure of must not become half transparent. SAM's own contour stays on purpose: compared with SAM on magnified tiles it is off
    by 1 px (median) and 3 px (95 %) of a 1920 px wide picture; matting by colour or by a guided filter did not improve it, a wide band made it worse"""
    u = np.clip((cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(.25*q, .3))-.3)/.4, 0, 1); r = max(1, int(round(.6*q))); E = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
    ins, near = [cv2.GaussianBlur(f((m > .5).astype(np.uint8), E).astype(np.float32), (0, 0), .7) for f in (cv2.erode, cv2.dilate)]; return np.maximum(u*u*(3-2*u)*near, ins)
