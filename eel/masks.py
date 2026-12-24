"""3b. Eel mask of every used picture from its own SAM features: detector mask -> interactive decoder with clicks from the carried mask -> tests -> repair.
Works outwards from A, B, C, so the carried mask always comes from a solved neighbour. python -m eel.masks solve [chains] [--force] | polish k n [t0 t1] | adopt | test"""
import sys, time, json
import torch
from .base import *
from . import carry as CR
from .carry import carry, bbox, iou, half
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Clicker:
    """prompt encoder + interactive decoder of SAM 3.1 only (the backbone pass is already stored)"""
    def __init__(self):
        from pipeline.sam_cpu_fp32 import build
        root = build(REPO / "sam3" / "sam3", WORK / "cache"); sys.path.insert(0, str(root))
        from sam3.sam.mask_decoder import MaskDecoder
        from sam3.sam.prompt_encoder import PromptEncoder
        from sam3.sam.transformer import TwoWayTransformer
        ck = torch.load(REPO / "checkpoints/sam3.1/sam3.1_multiplex.pt", map_location="cpu", weights_only=True, mmap=True); ck = ck.get("model", ck); sub = lambda p: {k[len(p):]: v.clone().float() for k, v in ck.items() if k.startswith(p)}
        self.pe = PromptEncoder(embed_dim=256, image_embedding_size=(72, 72), input_image_size=(1008, 1008), mask_in_chans=16); self.pe.load_state_dict(sub("tracker.model.interactive_sam_prompt_encoder."), assign=True)
        self.dec = MaskDecoder(num_multimask_outputs=3, transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8), transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256, use_high_res_features=True, iou_prediction_use_sigmoid=False, pred_obj_scores=True,
                               pred_obj_scores_mlp=True, use_multimask_token_for_obj_ptr=True, dynamic_multimask_via_stability=True, dynamic_multimask_stability_delta=.05, dynamic_multimask_stability_thresh=.98)
        self.dec.load_state_dict(sub("tracker.model.interactive_sam_mask_decoder."), assign=True); self.pe.eval(); self.dec.eval()
    def load(self, n):
        z = np.load(SAMD / f"{n:04d}.npz"); self.z = {k: z[k] for k in z.files if "|" in k or k == "crop"}; self.pix = torch.from_numpy(z["pix"].astype(np.float32)); self.hr = [torch.from_numpy(z[k].astype(np.float32)) for k in ("h0", "h1")]; self.crop = z["crop"]; return self
    @torch.inference_mode()
    def click(self, logits, pos, neg):
        c = torch.tensor([[[x * 1008, y * 1008] for x, y in pos + neg]], dtype=torch.float32); l = torch.tensor([[1] * len(pos) + [0] * len(neg)], dtype=torch.int32); mp = None if logits is None else torch.from_numpy(np.clip(logits, -10, 10).astype(np.float32))[None, None]
        sp, de = self.pe(points=(c, l), boxes=None, masks=mp); m, i, _, o = self.dec(image_embeddings=self.pix, image_pe=self.pe.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False, repeat_image=False, high_res_features=self.hr); return m[0, 0].numpy(), float(i[0, 0])


# grids: SAM cell (288 x 288 of the crop) <-> half-size full picture
def to_grid(m, crop): x0, y0, s = crop; k = s / 288; T = np.array([[k / 2, 0, (x0 + k / 2 - 1) / 2], [0, k / 2, (y0 + k / 2 - 1) / 2]], np.float64); return cv2.warpAffine(m.astype(np.float32), T, (288, 288), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
def to_half(p, crop): x0, y0, s = crop; k = 288 / s; T = np.array([[2 * k, 0, (.5 - x0 + .5) * k - .5], [0, 2 * k, (.5 - y0 + .5) * k - .5]], np.float64); return cv2.warpAffine(p.astype(np.float32), T, (W // 2, H // 2), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
def one_blob(m, hole=60):
    """largest component of a 0/1 mask, small holes closed (the open mouth belongs to the eel)"""
    k, l, s, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); m = (l == 1 + s[1:, 4].argmax()).astype(np.uint8) if k > 1 else m.astype(np.uint8); k, l, s, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for q in range(1, k):
        if l[0, 0] != q and s[q, 4] < 1e9 and not (s[q, 0] == 0 or s[q, 1] == 0 or s[q, 0] + s[q, 2] == m.shape[1] or s[q, 1] + s[q, 3] == m.shape[0]): m[l == q] = 1
    return m


def inner(m, k=1, rmin=1.5):
    """k most interior points of a 0/1 grid mask (normalised), each with its radius in cells"""
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1].copy(); o = []
    for _ in range(k):
        j = np.unravel_index(int(d.argmax()), d.shape)
        if d[j] < rmin: break
        o.append(((j[1] + .5) / 288, (j[0] + .5) / 288, float(d[j]))); cv2.circle(d, (int(j[1]), int(j[0])), int(max(2.2 * d[j], 14)), 0, -1)
    return o
def prompts(c, cell):
    """clicks from the carried mask c (grid): 3 most interior points, middle of the top 12 % (fin) and of the bottom 12 % (throat); negatives 25 source px outside"""
    ys, xs = np.nonzero(c); y0, y1 = ys.min(), ys.max() + 1; h = y1 - y0; pos = [p[:2] for p in inner(c, 3)]; d = cv2.distanceTransform(np.pad(c.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    for a, b in ((y0, y0 + max(.12 * h, 3)), (y1 - max(.12 * h, 3), y1)):
        q = np.zeros_like(d); q[int(a):int(np.ceil(b))] = d[int(a):int(np.ceil(b))]; j = np.unravel_index(int(q.argmax()), q.shape); pos.append(((j[1] + .5) / 288, (j[0] + .5) / 288))
    out = cv2.distanceTransform(1 - c.astype(np.uint8), cv2.DIST_L2, 5); g = 25 / cell; neg = []
    def side(row, dx):
        r = int(np.clip(row, y0, y1 - 1)); x = np.flatnonzero(c[r]); x = x.max() if dx > 0 else x.min()
        while 0 <= x + dx < 288 and out[r, x] < g: x += dx
        if out[r, x] >= .8 * g: neg.append(((x + .5) / 288, (r + .5) / 288))
    jaw = ys[xs == xs.min()].mean() if len(xs) else y0; side(jaw, -1); side(y0 + .62 * h, 1); side(y0 + .92 * h, 1); top = int(xs[ys == y0].mean()); y = y0 - g
    if y > 1: neg.append(((top + .5) / 288, (y + .5) / 288))
    b = int(xs[ys >= y1 - 2].mean()); y = y1 + g
    if y < 287: neg.append(((b + .5) / 288, (y + .5) / 288))
    return pos, neg


def skin_missed(n, m, thr=600):
    """raw bluish skin just outside the mask: area (source px) and half-size mask of the largest connected piece"""
    b = bbox(m); x0, y0, x1, y1 = [int(v) for v in np.clip([b[0] / 2 - 14, b[1] / 2 - 14, b[2] / 2 + 14, b[3] / 2 + 14], 0, [W // 2, H // 2, W // 2, H // 2])]; z = M.lab(half(n)[y0:y1, x0:x1].astype(np.float32) / 255); z = M.blur(z, 1.); q = m[y0:y1, x0:x1].astype(np.uint8)
    r = (cv2.dilate(q, M.ELL(8)) > 0) & (q == 0) & (z[..., 2] < -3.5) & (z[..., 0] > 20); k, l, s, _ = cv2.connectedComponentsWithStats(r.astype(np.uint8)); o = np.zeros_like(m)
    if k < 2: return 0, o
    j = 1 + s[1:, 4].argmax(); o[y0:y1, x0:x1] = l == j; return int(s[j, 4]) * 4, o


def solve(S, n, carried, tries=3, good=.95):
    """detector mask -> decoder with clicks where detector and carried mask agree. Repair clicks only if the result is off the carried mask (IoU < good) or misses
    bluish skin, and never a positive click on a region that is as dark as the hole. -> dict(logits on the 288 grid, crop, IoU, log)"""
    S.load(n); crop = S.crop; cell = crop[2] / 288; c = (to_grid(carried, crop) > .5).astype(np.uint8); best = None; L = to_grid(M.lab(half(n).astype(np.float32) / 255)[..., 0], crop)
    for key in ("moray eel|box", "moray eel|text", "eel|box", "fish|box"):
        for p, m in zip(S.z.get(key + "|p", ()), S.z.get(key + "|m", ())):
            v = float(p) ** .25 * iou(m > 0, c)
            if best is None or v > best[0]: best = (v, m.astype(np.float32), key, float(p))
    det = best[1]; d = one_blob(det > 0); both = one_blob(c & d) if iou(d, c) > .6 else c; pos, neg = prompts(both, cell); either = cv2.dilate(c | d, M.ELL(int(round(8 / cell)))); neg = [q for q in neg if not either[min(int(q[1] * 288), 287), min(int(q[0] * 288), 287)]]; lg = det; log = []; cand = []
    for k in range(tries + 1):
        lg, q = S.click(det if k == 0 else np.clip(lg, -10, 10), pos, neg); m = one_blob(lg > 0); I = iou(m, c); log.append(round(float(I), 3)); sk = skin_missed(n, one_blob(to_half(sig(lg), crop) > .5)); cand.append((I - .05 * (sk[0] > 600), lg, k, sk[0]))
        if I >= good and sk[0] <= 600: break
        a = [p for p in inner(c & (1 - m), 2, 4 / cell) if np.median(L[max(int(p[1] * 288) - 2, 0):int(p[1] * 288) + 3, max(int(p[0] * 288) - 2, 0):int(p[0] * 288) + 3]) > 22]; b = inner(m & (1 - c), 2, 4 / cell)
        if sk[0] > 600: a += inner((to_grid(sk[1], crop) > .5).astype(np.uint8), 1, 1.)
        if not a and not b: break
        pos = pos + [p[:2] for p in a]; neg = neg + [p[:2] for p in b]
    I, lg, k, sk = max(cand, key=lambda q: q[0]); return dict(logits=lg.astype(np.float16), crop=crop, iou=I, det_iou=iou(d, c), det=best[2], detp=best[3], tries=k, hist=log, npos=len(pos), nneg=len(neg))


# ---------- storage: half-size 0/1 mask (packed) + SAM logits + log
def save(n, m, r, how): MASKS.mkdir(exist_ok=True); np.savez(MASKS / f"tmp_{n:04d}.npz", bits=np.packbits(m.astype(np.uint8)), how=how, **{k: v for k, v in r.items()}); (MASKS / f"tmp_{n:04d}.npz").rename(MASKS / f"{n:04d}.npz")
def mask(n): return np.unpackbits(np.load(MASKS / f"{n:04d}.npz")["bits"])[:H * W // 4].reshape(H // 2, W // 2)


def picture(S, n, carried, refined, tries=3):
    r = solve(S, n, carried, tries); m = one_blob(to_half(sig(r["logits"].astype(np.float32)), r["crop"]) > .5); I = iou(m, carried); how = "sam"
    if I < .92: m, how = refined_keep(n, carried, refined), "flow"
    r["iou"] = I; return m, r, how
def refined_keep(n, carried, refined):
    """last resort: the refined mask, but at the neck (left of the head, below its middle) and at the throat (lowest quarter) the carried one"""
    b = bbox(carried) / 2; q = refined.copy(); y0, y1, x0, x1 = b[1], b[3], b[0], b[2]; Y, X = np.mgrid[0:H // 2, 0:W // 2]; z = (Y > y0 + .72 * (y1 - y0)) | ((X < x0 + .3 * (x1 - x0)) & (Y > y0 + .3 * (y1 - y0)) & (n / FPS < 9.3)); q[z] = np.maximum(refined, carried)[z]; return one_blob(q)


def follow(names, force=False):
    """solve the chains side by side, always the next picture whose SAM features are there; runs behind the backbone pass"""
    torch.set_num_threads(1); torch.set_flush_denormal(True); S = Clicker(); t0 = time.time(); L = []; st = {}
    for k in names: c = CR.chains()[k]; st[k] = [c if c[0] == ANCHOR[k[0]] else [ANCHOR[k[0]]] + c, 0]
    while st:
        busy = False
        for k in list(st):
            c, i = st[k]
            if i == len(c): del st[k]; continue
            n = c[i]; p = MASKS / f"{n:04d}.npz"
            if force and i > 0 or not p.exists():
                if not (SAMD / f"{n:04d}.npz").exists(): continue
                if i == 0: carried = refined = (M.outline(k[0], W // 2, H // 2) > .5).astype(np.uint8)
                else: carried, refined = carry(mask(c[i - 1]), c[i - 1], n)
                m, r, how = picture(S, n, carried, refined); save(n, m, r, how); L.append((n, k, how, float(r["iou"]), float(r["det_iou"]), r["hist"]))
                if how == "flow" or r["iou"] < .95 or len(L) % 50 == 0: print(f"[{k}] f{n} t{n / FPS:.1f} {how} IoU {r['iou']:.3f} detector {r['det_iou']:.3f} {r['hist']}", flush=True)
            st[k][1] += 1; busy = True
        if not busy: time.sleep(4)
    q = np.array([l[3] for l in L]) if L else np.ones(1); print(f"solved {len(L)} pictures, {time.time() - t0:.0f}s, IoU with carried min {q.min():.3f} median {np.median(q):.3f}; repaired {[l[0] for l in L if len(l[5]) > 1]}; flow {[l[0] for l in L if l[2] == 'flow']}", flush=True)


def _t(a):
    n, p, q = a; m = mask(n); b = bbox(m); o = dict(n=n, area=int(m.sum()) * 4, box=b.tolist(), skin=skin_missed(n, m)[0], how=str(np.load(MASKS / f"{n:04d}.npz")["how"])); d = []
    for j in (p, q):
        if j is not None: c = carry(mask(j), j, n)[0]; d.append(c); o["prev" if j == p else "next"] = round(float(iou(m, c)), 4)
    if len(d) == 2:                                     # pieces where both neighbours agree against this picture
        for nm, z in (("lost", (d[0] & d[1]) & (1 - m)), ("extra", (1 - (d[0] | d[1])) & m)): o[nm] = round(float(cv2.distanceTransform(np.pad(z.astype(np.uint8), 1), cv2.DIST_L2, 5).max()) * 4, 1)     # thickness, source px
    return o
def test(show=True):
    from multiprocessing import Pool
    U = [n for n in used() if (MASKS / f"{n:04d}.npz").exists()]; cv2.setNumThreads(1)
    with Pool(4) as P: R = P.map(_t, [(n, U[i - 1] if i else None, U[i + 1] if i + 1 < len(U) else None) for i, n in enumerate(U)], chunksize=4)
    A = np.array([r["area"] for r in R], float); N = np.array(U)
    for r in R: r["darea"] = round(float(r["area"] / np.median(A[np.abs(N - r["n"]) <= 9]) - 1), 4); r["fail"] = [k for k, v in dict(iou=min(r.get("prev", 1), r.get("next", 1)) < .92, area=abs(r["darea"]) > .05, skin=r["skin"] > 600).items() if v]
    json.dump(R, open(WORK / "mask_test.json", "w")); I = np.array([min(r.get("prev", 1), r.get("next", 1)) for r in R])
    if show:
        print(f"{len(R)} masks: IoU with carried neighbours min {I.min():.3f} median {np.median(I):.3f}; area dev max {max(abs(r['darea']) for r in R):.3f}; missed skin max {max(r['skin'] for r in R)}; lost/extra thickness max {max(r.get('lost', 0) for r in R)}/{max(r.get('extra', 0) for r in R)} px; flow {[r['n'] for r in R if r['how'] == 'flow']}")
        for a, n in ANCHOR.items():
            if n in U: print(a, "IoU with outline %.3f" % iou(mask(n), M.outline(a, W // 2, H // 2) > .5), end="  ")
        F = [r for r in R if r["fail"]]; print("\nfailing", len(F), [(r["n"], round(r["n"] / FPS, 1), r["fail"], r.get("prev"), r.get("next"), r["darea"], r["skin"]) for r in F][:40]); D = []
        for row in M.TABLE:
            r = min(R, key=lambda r: abs(r["n"] / FPS - row[0]))
            if abs(r["n"] / FPS - row[0]) < .1: D.append((row[0], *np.round(np.array(r["box"]) - row[1:5]).astype(int).tolist()))
        print("mask box - table box (t, x0, y0, x1, y1):", D)
    return R


# ---------- polish: pieces SAM is undecided about (logit near 0) flip between pictures. SAM's own evidence, averaged over +-9 source frames along the motion, decides
# where to click; the decoder then runs again on the picture's own features. The dark fin membrane counts as eel, as in photo C (phased in over t 22-24, where it appears)
def evidence(n):
    """SAM logits as a half-size map, -4..4"""
    z = np.load(MASKS / f"{n:04d}.npz"); return mask(n) * 8. - 4. if str(z["how"]) == "flow" else np.clip(to_half(np.clip(z["logits"].astype(np.float32), -4, 4) + 4, z["crop"]) - 4, -4, 4)
def consensus(n, U):
    """0/1 half-size target of picture n, and the averaged evidence"""
    m = mask(n); b = bbox(m); w = CR.window(b); g = lambda j: cv2.cvtColor(CR.cut(half(j), w), cv2.COLOR_RGB2GRAY); c1 = g(n); h, k = c1.shape; X, Y = np.meshgrid(np.arange(k, dtype=np.float32), np.arange(h, dtype=np.float32)); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); i = U.index(n); s = CR.cut(evidence(n), w) * 1.; q = 1.
    for j in U[max(i - 4, 0):i + 5]:
        if j == n or abs(j - n) > 9: continue
        f = dis.calc(c1, g(j), None); v = np.exp(-.5 * ((j - n) / 4.) ** 2); s = s + v * cv2.remap(CR.cut(evidence(j), w).astype(np.float32), X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderValue=-4); q += v
    s = s / q; thr = np.zeros_like(s); xs, ys = X * 2 + w[0], Y * 2 + w[1]
    if n / FPS > 22: thr[(xs > b[0] + .68 * (b[2] - b[0])) & (ys > b[1] + .08 * (b[3] - b[1])) & (ys < b[1] + .55 * (b[3] - b[1]))] = -.8 * min((n / FPS - 22) / 2, 1)
    o = np.zeros_like(m); o[w[1] // 2:(w[1] + CR.WH) // 2, w[0] // 2:(w[0] + CR.WW) // 2] = s > thr; e = np.full(m.shape, -4., np.float32); e[w[1] // 2:(w[1] + CR.WH) // 2, w[0] // 2:(w[0] + CR.WW) // 2] = s - thr; return one_blob(o), e
thick = lambda z: float(cv2.distanceTransform(np.pad(z.astype(np.uint8), 1), cv2.DIST_L2, 5).max()) * 4
def polish(k, n_, U, lim=5., dst=None):
    """writes the polished masks beside the originals (work/mask_p), so that every picture sees the unpolished evidence of its neighbours"""
    torch.set_num_threads(1); torch.set_flush_denormal(True); S = Clicker(); dst = WORK / "mask_p"; dst.mkdir(exist_ok=True); o = []
    for n in U[k::n_]:
        if (dst / f"{n:04d}.npz").exists(): continue
        z = np.load(MASKS / f"{n:04d}.npz"); r = {q: z[q] for q in z.files if q not in ("bits", "how")}; m = mask(n); T, ev = consensus(n, U); e = lambda m: max(thick(T & (1 - m)), thick(m & (1 - T))); e0 = e(m); how = str(z["how"]); best = (e0, m, None, 0)
        if e0 > lim and how == "sam":
            S.load(n); crop = S.crop; cell = crop[2] / 288; G = (to_grid(T, crop) > .5).astype(np.uint8); pos, neg = prompts(G, cell); lg = z["logits"].astype(np.float32); cur = m
            for t in range(1, 4):
                c = (to_grid(cur, crop) > .5).astype(np.uint8); pos = pos + [q[:2] for q in inner(G & (1 - c), 2, 1.)]; neg = neg + [q[:2] for q in inner(c & (1 - G), 2, 1.)]; lg, _ = S.click(lg, pos, neg); cur = one_blob(to_half(sig(lg), crop) > .5); c = (e(cur), cur, lg, t)
                if c[0] < best[0] and iou(cur, T) > iou(m, T) - .002: best = c
                if best[0] <= lim: break
            if best[0] > lim:                            # still undecided: the averaged evidence breaks the tie, only where this picture's own logit is within +-0.8
                lg = (best[2] if best[2] is not None else z["logits"]).astype(np.float32); g = to_grid(ev, crop); q = np.where(np.abs(lg) < .8, lg + np.clip(g, -.8, .8), lg); cur = one_blob(to_half(sig(q), crop) > .5); c = (e(cur), cur, q, 9)
                if c[0] < best[0]: best = c
            if best[3]: r.update(logits=best[2].astype(np.float16), polished=best[3])
            o.append((n, round(e0), round(best[0]), best[3]))
        np.savez(dst / f"tmp_{n:04d}.npz", bits=np.packbits(best[1].astype(np.uint8)), how=how, **r); (dst / f"tmp_{n:04d}.npz").rename(dst / f"{n:04d}.npz")
    print(f"[polish{k}] (picture, px before, px after, tries; 9 = tie broken)", o, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "solve": follow([q for q in a[1:] if q[0] != "-"] or list(CR.chains()), "--force" in a)
    elif a[0] == "polish": U = used(); lo, hi = (float(a[3]), float(a[4])) if len(a) > 4 else (0, 99); polish(int(a[1]), int(a[2]), [n for n in U if lo <= n / FPS <= hi])
    elif a[0] == "adopt": MASKS.rename(WORK / "mask_sam"); (WORK / "mask_p").rename(MASKS)
    else: test()
