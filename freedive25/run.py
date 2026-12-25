"""The 25 s vertical cut, step by step. Every step can be stopped and started again: what exists is not computed twice.
    python freedive25/run.py probe VIDEO PHOTO PHOTO PHOTO PHOTO PHOTO           the five graded photos in any order (ungraded stills among them are recognised and left out)
    python freedive25/run.py track                                               camera motion, exposure, which photo belongs to which moment of the clip
    python freedive25/run.py masks [MINUTES]                                    starts the two mask workers (hours), waits 9 minutes, says how far they are: again and again until it says ALL DONE
    python freedive25/run.py review                                              contact sheets of all masks, list of the suspicious ones
    python freedive25/run.py redo FRAME,FRAME [MARGINS] [x0 y0 x1 y1]            ask again for single pictures
    python freedive25/run.py looks | camera | crops | grade | finish | check
DIVE_WORK = work folder, DIVE_ONLY = output frames of a trial run, e.g. 104:148,270,345 (then finish writes only these)"""
import sys, os, json, subprocess, time, pickle, multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
HERE = Path(__file__).resolve().parent; REPO = HERE.parent; sys.path.insert(0, str(HERE))
import plan
WORK = Path(os.environ.get("DIVE_WORK", REPO/"work"/"dive")); CPU = os.cpu_count() or 4; OUT = REPO/"output"/"freedive_25s_9x16.mp4" if not os.environ.get("DIVE_ONLY") else WORK/"trial.mp4"
OW, OH, FPS, T = plan.OW, plan.OH, plan.FPS, plan.timeline(); CRF, AMOUNT, SIGMA, GRAIN = 15, .75, 1.2, .8
meta = lambda: json.loads((WORK/"meta.json").read_text())
folder = lambda n: ((WORK/n).mkdir(parents=True, exist_ok=True), WORK/n)[1]

def outs():
    """output frames of this run"""
    q = os.environ.get("DIVE_ONLY"); return list(range(len(T))) if not q else sorted({j for a in q.split(",") for j in (range(*map(int, a.split(":"))) if ":" in a else [int(a)])})

def used():
    """source frames that are masked and graded (the photos' own frames always), and those that end up blurred"""
    t = [T[j] for j in outs()]; blurred = {x[2] for x in t if x[0] == "mean"}; return sorted({x[1] for x in t if x[0] == "real"} | {i for x in t if x[0] == "rife" for i in x[1:3]} | blurred | set(plan.REF.values())), blurred

def pool(n=CPU):
    """fresh processes: a fork would inherit the thread pools of OpenCV and torch and can hang for ever"""
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))

def parallel(f, jobs, n=CPU):
    with pool(n) as p: return list(p.map(f, jobs))

def save(path, x): np.save(str(path)+".tmp.npy", (np.clip(x, 0, 1)*65535+.5).astype(np.uint16)); os.replace(str(path)+".tmp.npy", path)
load = lambda path: np.load(path).astype(np.float32)/65535
def stale(*names):
    """the step before has new results: pictures made with the old ones are thrown away"""
    n = [f.unlink() for d in names for f in (WORK/d).glob("[0-9]*")]
    if n: print("results changed:", len(n), "old files removed from", names)

# ---- source ------------------------------------------------------------------------------------------------------------------------------
def read(i0, i1, size=None, deep=False):
    """yields (i, RGB picture) for the source frames i0 .. i1-1 of the plan. Frames are picked by their time stamp: a seek that lands on the next keyframe silently skips the B-frames
    before it, so the decoder starts .6 s early and everything before the wanted frame is dropped by time, never by counting"""
    m = meta(); w, h = size or (m["w"], m["h"]); a = max(i0, 0); n = w*h*3*(2 if deep else 1); ts = np.load(WORK/"pts.npy"); k = a+m["shift"]
    if k >= len(ts): return
    vf = f"select='gte(t,{ts[k]-.3/m['fps']:.6f})',scale={w}:{h}:flags={'area' if size else 'bicubic'}+accurate_rnd+full_chroma_int:in_color_matrix={m['matrix']}:in_range={m['range']}:out_range=pc,format={'rgb48le' if deep else 'rgb24'}"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-copyts", "-ss", f"{max(ts[k]-m['start']-.6, 0):.6f}", "-i", m["src"], "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(i1-a), "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=1 << 24)
    try:
        for i in range(a, i1):
            b = p.stdout.read(n)
            if len(b) < n: break
            yield i, np.frombuffer(b, np.uint16 if deep else np.uint8).reshape(h, w, 3)
    finally: p.kill(); p.wait()

def probe(src, *photos):
    folder(""); (REPO/"work").mkdir(exist_ok=True); (REPO/"work"/".gitignore").write_text("*\n"); v = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-show_entries", "packet=pts_time,flags", "-of", "json", src], capture_output=True, text=True, check=True).stdout); start = float(v["format"].get("start_time", 0))
    ts = sorted((float(q["pts_time"]), q["flags"][0] == "K") for q in v["packets"] if "pts_time" in q and "D" not in q["flags"]); np.save(WORK/"pts.npy", [t for t, _ in ts]); np.save(WORK/"keys.npy", [i for i, (_, k) in enumerate(ts) if k]); v = v["streams"][0]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-frames:v", "1", str(WORK/"first.png")], check=True); h, w = cv2.imread(str(WORK/"first.png")).shape[:2]; (a, b), (c, d) = [map(int, v[q].split("/")) for q in ("r_frame_rate", "avg_frame_rate")]; fps = a/b if abs(a/b*d/c-1) < .01 else c/d       # the average alone is a little off and would shift the seeking
    m = dict(src=str(Path(src).resolve()), w=w, h=h, fps=fps, n=len(ts), start=start, codec=v["codec_name"], pix=v["pix_fmt"], transfer=v.get("color_transfer"), matrix={"bt2020nc": "bt2020nc", "smpte170m": "smpte170m"}.get(v.get("color_space"), "bt709"),
             range="pc" if v.get("color_range") == "pc" else "tv", scale=w/plan.W, shift=0, files=[str(Path(p).resolve()) for p in photos], photos={}); (WORK/"meta.json").write_text(json.dumps(m, indent=1)); print(m)
    for bad, text in ((abs(w/h-plan.W/plan.H) > .01, "not the 8:7 picture the plan was made for: camera widths and boxes have to be redone"), (abs(fps-FPS) > .01, "not 59.94 fps: the speed map counts source frames and has to be converted"), (m["n"] < 2227, "shorter than the plan"), (m["transfer"] in ("smpte2084", "arib-std-b67"), "HDR transfer: bring it to BT.709 first, the looks were measured there"), (w < 2160, "small copy: fine for a trial, not for the delivery")):
        if bad: print("WARNING:", text)

def _track(a):
    import look; cv2.setNumThreads(1); i0, i1 = a; R, thumbs, prev = [], [], None
    for i, f in read(max(i0-1, 0), i1, (960, 840)):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY); th = cv2.resize(f, (160, 140), interpolation=cv2.INTER_AREA)
        if i < i0: first = th
        else: R.append([i, look.level(f.astype(np.float32)/255), *(v for t in plan.TOPS for v in (plan.motion(prev, g, plan.box_at(i-1), t) if prev is not None else (0, 0, 0, 1)))]); thumbs.append(th)
        prev = g
    return np.array(R), np.stack(thumbs), first if i0 else None

def _single(i): return cv2.resize(next(read(i, i+1, (960, 840)))[1], (160, 140), interpolation=cv2.INTER_AREA)

def track():
    m = meta(); N = min(m["n"]-m["shift"], 2267); q = np.linspace(0, N, CPU+1).astype(int); Z = parallel(_track, list(zip(q[:-1], q[1:]))); R = np.vstack([z[0] for z in Z]); th = np.concatenate([z[1] for z in Z])
    bad = [k for k in range(1, len(Z)) if np.abs(Z[k][2].astype(int)-Z[k-1][1][-1]).mean() > .05]
    K = [int(k)-m["shift"]-d for k in np.load(WORK/"keys.npy") for d in (1, 2)]; K = [k for k in K if 0 < k < N]; K = [K[j] for j in np.unique(np.linspace(0, len(K)-1, 12).astype(int))] if K else []       # the frames right before a keyframe are the ones a seek gets wrong
    bad += [k for k, t in zip(K, parallel(_single, K)) if np.abs(t.astype(int)-th[k]).mean() > .05]; print("frames", len(R), "| seeking is frame-exact:", not bad, f"({len(K)+len(Z)-1} places tested)", bad or "");
    lv = R[:, 1]; C = R[:, 2:].reshape(len(R), len(plan.TOPS), 4); C[0] = C[1]; V, low = plan.settle(C); V[0] = (0, 0, 0, 1); R = np.c_[R[:, 0], V, lv]; print("frames whose motion was filled in from their neighbours", int(low.sum()), "| share of agreeing corners", round(float(np.median(V[:, 3])), 2))
    np.savez(WORK/"track.npz", R=R, level=R[:, 5]); lab = lambda x: cv2.cvtColor(x.astype(np.float32)/255, cv2.COLOR_RGB2Lab); n = lambda v: (v-v.mean())/(v.std()+1e-6)
    g = lambda x: (lambda l: n(l-cv2.GaussianBlur(l, (0, 0), 12)).ravel())(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)); H = np.stack([g(t) for t in th]); F = []
    for f in m["files"]: r = cv2.cvtColor(cv2.resize(cv2.imread(f), (160, 140), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB); c = H@g(r)/H.shape[1]; j = int(c.argmax()); F.append((j, float(c[j]), float(np.linalg.norm(lab(r)-lab(th[j]), axis=2).mean()), f))
    G = []                                                                                                 # photos of the same moment, in the order of the clip
    for x in sorted(F): G[-1].append(x) if G and x[0]-G[-1][-1][0] <= 8 else G.append([x])
    if len(G) != 5: print("WARNING: the photos belong to", len(G), "moments instead of 5:", [(j, round(c, 2), Path(f).name) for j, c, _, f in sorted(F)]); return
    P = {k: max(x, key=lambda q: q[2]) for k, x in zip(sorted(plan.REF, key=plan.REF.get), G)}; d = {k: x[0]-plan.REF[k] for k, x in P.items()}
    for k, (j, c, e, f) in sorted(P.items()): print(f"photo {k} = {Path(f).name}: frame {j} (plan {plan.REF[k]}), correlation {c:.2f}, colour distance to the raw frame {e:.0f}"+("  WARNING: this one looks ungraded" if e < 4 else ""))
    v = np.array(list(d.values())); m["photos"] = {k: x[3] for k, x in P.items()}; off = int(np.median(v)) if np.abs(v).max() > 3 and np.ptp(v) <= 3 else 0; m["shift"] += off; (WORK/"meta.json").write_text(json.dumps(m, indent=1))
    if off: print("the file starts", off, "frames earlier than the plan: shift noted, measuring again"); return track()
    print("photos sit where the plan expects them" if np.abs(v).max() <= 3 else f"WARNING: photos are off by {d} frames")

# ---- masks -------------------------------------------------------------------------------------------------------------------------------
def box_of(z):
    """box of the diver in a mask file, 3840 px units"""
    cb = z["cb"]; y, x = np.nonzero(z["diver"] > 127); s = np.array([cb[2]-cb[0], cb[3]-cb[1]])/288; return np.r_[cb[:2]+s*[x.min(), y.min()], cb[:2]+s*[x.max()+1, y.max()+1]] if len(x) > 200 else None

def expect(i):
    """expected box of source frame i, and what the crop has to hold: the half-second boxes moved along with the camera's jolts, the same a third of a second either way, the nearest finished mask"""
    P = np.load(WORK/"track.npz")["R"]; P = np.cumsum(P[:, 1:3], 0); at = lambda a: np.tile(P[np.clip(a, 0, len(P)-1)], 2); f = sorted(plan.BOX); B = np.array([plan.BOX[a]-at(a) for a in f]); lim = [plan.W, plan.H]*2; want = np.clip(np.array([np.interp(i, f, B[:, k]) for k in range(4)])+at(i), 0, lim)
    for d in (1, 2, 3, 4, 5, 6, 7, 8):
        for j in (i-d, i+d):
            if (WORK/f"sam/{j:04d}.npz").exists():
                b = box_of(np.load(WORK/f"sam/{j:04d}.npz"))
                if b is not None: return want, [plan.box_at(k) for k in (i-20, i, i+20)]+[np.clip(b+at(i)-at(j), 0, lim)]
    return want, [plan.box_at(k) for k in (i-20, i, i+20)]

def _mask(det, i, f, box=None, **kw):
    """seabed first (whole picture), then the diver (crop); written as one small file"""
    import mask as MK; s = meta()["scale"]; x = f.astype(np.float32)/255; down = 19 < i/FPS < 31; b = det.ask(cv2.resize(x, (1920, 1680), interpolation=cv2.INTER_AREA) if x.shape[1] > 1920 else x, ["ocean floor"]+["rock"]*down); bed = MK.seabed(b, down)
    want, around = (box, []) if box else expect(i); o = MK.find(det, x, want, around, s, bed, **kw); u8 = lambda v: (v*255+.5).astype(np.uint8); t = WORK/f"sam/tmp{os.getpid()}.npz"
    np.savez_compressed(t, cb=o["cb"], diver=u8(o["diver"]), shorts=u8(o["shorts"]), bed=u8(bed), info=json.dumps(dict(o["info"], bed={w: np.round(p, 2).tolist() for w, (p, _) in b.items()}), default=float)); os.replace(t, WORK/f"sam/{i:04d}.npz"); return o["info"]

def sam(k, n):
    """worker k of n; two workers eat the same share from both ends, so none of them runs dry early"""
    import sam as S; k, n = int(k), int(n); share = np.array_split(np.array(used()[0]), (n+1)//2)[k//2].tolist(); folder("sam"); there = lambda i: (WORK/f"sam/{i:04d}.npz").exists(); det = None; cv2.setNumThreads(1); t0 = time.time(); c = 0
    while todo := [i for i in share if not there(i)]:
        run = [i for i in todo[:4] if i-todo[0] < 40] if k % 2 == 0 else [i for i in todo[-4:] if todo[-1]-i < 40][::-1]      # four by four, forward and backward: they meet with next to nothing done twice
        det = det or S.Detector(max(1, CPU//n), WORK/"answers"); c0 = c
        F = {i: f for i, f in read(min(run), max(run)+1) if i in run}                                          # read first: a 4K decoder beside SAM would not fit into memory
        for i in run:
            if i not in F or there(i): continue
            o = _mask(det, i, F.pop(i)); c += 1
            if c < 4 or c % 20 == 0 or not o["ok"] or "tries" in o: print(f"[{k}] f{i} {o} | {sum(map(there, share))}/{len(share)} done, {(time.time()-t0)/c:.0f} s per picture of this worker", flush=True)
        if c == c0 and not any(map(there, run)): return print(f"[{k}] STOPPED: the file gives no pictures for {run}", flush=True)
    print(f"[{k}] all done", flush=True)

def masks(minutes="9"):
    """starts the two workers if they are not running, waits and reports. The workers live on between two calls, every mask is a file of its own, and a worker that died is started again: call it
    until it says ALL DONE. Waiting here on purpose: a machine whose session sits idle is switched off, and the workers with it"""
    folder("sam"); ids = used()[0]; left = lambda: [i for i in ids if not (WORK/f"sam/{i:04d}.npz").exists()]; pid = lambda k: WORK/f"worker{k}.pid"; t0 = time.time(); born = [0, 0]
    def alive(k):
        try: return b"run.py" in Path(f"/proc/{int(pid(k).read_text())}/cmdline").read_bytes()
        except (OSError, ValueError): return False
    while (n := len(left())) and time.time()-t0 < 60*float(minutes):
        for k in (0, 1):
            if not alive(k) and n > k and born[k] < 2: born[k] += 1; pid(k).write_text(str(subprocess.Popen([sys.executable, __file__, "sam", str(k), "2"], stdout=open(WORK/f"worker{k}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True).pid)); time.sleep(2)
        if not any(map(alive, (0, 1))): print("both workers stopped, the end of their logs:"); [print(f"[{k}]", *(WORK/f"worker{k}.log").read_text().splitlines()[-6:], sep="\n   ") for k in (0, 1)]; return
        time.sleep(3)
    f = sorted((WORK/f"sam/{i:04d}.npz").stat().st_mtime for i in ids if (WORK/f"sam/{i:04d}.npz").exists()); f = [t for t in f if t > time.time()-1800]; v = (f[-1]-f[0])/(len(f)-1) if len(f) > 4 else None; n = len(left())
    print(f"{len(ids)-n} of {len(ids)} masks |", "ALL DONE: now review" if not n else (f"{v:.0f} s per picture, about {n*v/3600:.1f} h left | " if v else "")+"NOT DONE: call this again at once")

def redo(frames, margins=".5,.9,.15", *box):
    """ask again for single pictures: redo 2100,2101 [margins of the crop] [x0 y0 x1 y1 = the diver's box in 3840 px units]"""
    import sam as S; det = S.Detector(CPU, WORK/"answers"); folder("sam")
    for i in map(int, frames.split(",")): print(i, _mask(det, i, next(read(i, i+1))[1], tuple(map(float, box)) or None, margins=tuple(map(float, margins.split(",")))), flush=True)
    for d in ("crop", "graded"): [f.unlink() for i in map(int, frames.split(",")) for f in (WORK/d).glob(f"{i:04d}*")]

def _tiles(a):
    cv2.setNumThreads(1); ids, note = a; R = {}
    for i, f in (x for g in np.split(ids, np.flatnonzero(np.diff(ids) > 24)+1) for x in read(int(g[0]), int(g[-1])+1)):
        if i not in ids: continue
        z = np.load(WORK/f"sam/{i:04d}.npz"); k = meta()["scale"]; m = z["diver"]; cb = z["cb"]; s = np.array([cb[2]-cb[0], cb[3]-cb[1]])/288; b = box_of(z); b = cb if b is None else b
        r = np.r_[np.maximum(b[:2]-90, 0), np.minimum(b[2:]+90, [plan.W, plan.H])]; g = min(330/(r[2]-r[0]), 300/(r[3]-r[1])); M = np.float32([[g/k, 0, -r[0]*g], [0, g/k, -r[1]*g]]); t = cv2.warpAffine(cv2.GaussianBlur(f, (0, 0), max(.4*k/g, .1)), M, (330, 300)); t = np.clip(t.astype(np.float32)*1.35, 0, 255).astype(np.uint8)
        e = cv2.warpAffine(m, np.float32([[s[0]*g, 0, (cb[0]-r[0])*g], [0, s[1]*g, (cb[1]-r[1])*g]]), (330, 300), flags=cv2.INTER_CUBIC) > 127; c, _ = cv2.findContours(e.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); t = np.ascontiguousarray(t); cv2.drawContours(t, c, -1, (255, 255, 0), 1); cv2.putText(t, f"f{i} {i/FPS:.2f}s {note.get(i, '')}", (5, 14), 0, .42, (255, 80, 80) if i in note else (255, 255, 255), 1)
        v = np.clip(cv2.resize(f, (165, 144), interpolation=cv2.INTER_AREA)*1.35, 0, 255).astype(np.uint8); c, _ = cv2.findContours((cv2.resize(bed_at(i), (165, 144)) > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, c, -1, (255, 160, 0), 1); cv2.putText(v, str(i), (3, 12), 0, .4, (255, 255, 255), 1); R[i] = t, v
    return R

def review():
    """all masks as contact sheets, and the pictures whose mask disagrees with the seabed answer or with both neighbours while these agree with each other"""
    import mask as MK; ids = [i for i in used()[0] if (WORK/f"sam/{i:04d}.npz").exists()]; Z = np.load(WORK/"track.npz")["R"]; P = np.stack([np.cumsum(Z[:, 1]), np.cumsum(Z[:, 2])], 1); M, note = {}, {}
    for i in ids:
        z = np.load(WORK/f"sam/{i:04d}.npz"); q = json.loads(str(z["info"])); M[i] = MK.on_grid(z["diver"]/255., z["cb"]); n = [] if q["ok"] else ["NOT FOUND"]; n += ["cut "+"+".join(q["cut"])] if q["cut"] else []; n += [f"spill {q['spill']:.3f}"] if q["spill"] >= .01 else []; r = MK.ragged(z["diver"]/255.); n += [f"ragged {r[0]}/{r[1]:.2f}"] if MK.rough(r) else []
        if n: note[i] = " ".join(n)
    def same(a, b): d = (P[b]-P[a])*(960/plan.W); s = cv2.warpAffine(M[a], np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (960, 840)) > .5; t = M[b] > .5; return (s & t).sum()/max((s | t).sum(), 1)
    for a, i, b in zip(ids, ids[1:], ids[2:]):
        if b-a <= 12:
            l, r, x = same(a, i), same(i, b), same(a, b)
            if max(l, r) < x-.03: note[i] = (note.get(i, "")+f" odd {l:.2f}/{r:.2f}/{x:.2f}").strip()
    for i in ids:
        d = float(((bed_at(i, False) > .5) != (np.load(WORK/f"sam/{i:04d}.npz")["bed"] > 127)).mean())
        if d > .06: note[i] = (note.get(i, "")+f" seabed unlike neighbours {d:.2f}").strip()
    J = [ids[a:a+30] for a in range(0, len(ids), 30)]; [f.unlink() for f in WORK.glob("review_*.jpg")]; T, n = {}, 0
    for R in parallel(_tiles, [(j, note) for j in J]): T.update(R)
    for name, k, cols, rows in (("review", 0, 6, 5), ("review_seabed", 1, 12, 10)):
        for a in range(0, len(ids), cols*rows): t = [T[i][k] for i in ids[a:a+cols*rows]]; t += [np.zeros_like(t[0])]*(-len(t) % cols); cv2.imwrite(str(WORK/f"{name}_{a//(cols*rows):02d}.jpg"), np.vstack([np.hstack(t[b:b+cols]) for b in range(0, len(t), cols)])[..., ::-1], [1, 90]); n += 1
    print(len(ids), "of", len(used()[0]), "masks |", n, "sheets", WORK/"review_*.jpg", "| suspicious:", len(note)); [print("  ", i, f"{i/FPS:.2f} s", t) for i, t in sorted(note.items())]

def bed_at(i, fill=True):
    """seabed of source frame i, whole picture, 288x288. It is a colour weight without a visible edge: median of its own mask and those of up to two pictures either way, moved along with
    the scene, so that one odd answer cannot flash. In side views everything below the horizon counts, also a near rock SAM leaves out in some pictures"""
    there = lambda q: [j for j in q if (WORK/f"sam/{j:04d}.npz").exists()]; l, r = there(range(i-12, i)), there(range(i+1, i+13)); n = min(len(l), len(r), 2); P = np.load(WORK/"track.npz")["R"]; P = np.cumsum(P[:, 1:3], 0)*(288/np.array([plan.W, plan.H]))
    bed = np.median([cv2.warpAffine(np.load(WORK/f"sam/{j:04d}.npz")["bed"].astype(np.float32)/255, np.float32([[1, 0, P[i][0]-P[j][0]], [0, 1, P[i][1]-P[j][1]]]), (288, 288), borderMode=cv2.BORDER_REPLICATE) for j in [i]+(l[len(l)-n:]+r[:n] if n else [])], 0).astype(np.float32)
    if fill and not 19 < i/FPS < 31: _, c = cv2.connectedComponents((bed <= .5).astype(np.uint8), connectivity=4); bed[(bed <= .5) & ~np.isin(c, np.unique(c[0]))] = 1.
    return bed

def masks_at(i, X, Y):
    """soft masks diver, shorts, seabed of source frame i at the positions X, Y (3840 px units) and the size of a mask pixel in these units. Diver and shorts are this very picture's own"""
    f = lambda m, b: np.clip(cv2.remap(m.astype(np.float32), ((X-b[0])*(288/(b[2]-b[0]))-.5).astype(np.float32), ((Y-b[1])*(288/(b[3]-b[1]))-.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
    z = np.load(WORK/f"sam/{i:04d}.npz"); cb = z["cb"]; return f(z["diver"]/255., cb), f(z["shorts"]/255., cb), f(bed_at(i), (0, 0, plan.W, plan.H)), max(cb[2]-cb[0], cb[3]-cb[1])/288

# ---- looks -------------------------------------------------------------------------------------------------------------------------------
def pair(k):
    """photo k and its own video frame, registered, with the masks of that frame"""
    import look; cv2.setNumThreads(1); i = plan.REF[k]; m = meta(); raw = next(read(i, i+1, deep=True))[1].astype(np.float32)/65535; ref = cv2.imread(m["photos"][str(k)])[..., ::-1].astype(np.float32)/255; x, y, M, cc = look.register(raw, ref); h, w = y.shape[:2]
    u, v = np.meshgrid(np.arange(w), np.arange(h)); X, Y = [(M[r, 0]*u+M[r, 1]*v+M[r, 2]+.5)/m["scale"] for r in (0, 1)]; diver, sh, bed, _ = masks_at(i, X, Y); diver = diver > .5; return dict(k=k, i=i, x=x, y=y, X=X, Y=Y, diver=diver, shorts=(sh > .5) & diver, bed=(bed > .5) & ~diver, cc=cc)

def classes(p):
    """bool masks of a pair for the reports: water, seabed, skin, shorts, dark gear"""
    import look; l = look.lab(p["y"]); e = look.erode; out = e(~p["diver"], 5); sk = look.skin(l, e(p["diver"], 1)*1., look.blur(p["shorts"]*1., 1)) > .6; b = e(p["diver"], 2); return dict(water=out & ~p["bed"], seabed=out & p["bed"], skin=sk, shorts=e(p["shorts"], 1), gear=b & (l[..., 0] < 30))

def de(a, b):
    from skimage.color import deltaE_ciede2000; import look; g = lambda q: look.lab(cv2.GaussianBlur(q, (0, 0), 1.2)); return deltaE_ciede2000(g(a), g(b))

def _prep(k): import look; p = pair(k); return p, look.prep(p["x"], p["y"], p["diver"])
def _fit(a):
    import look, torch; torch.set_num_threads(1); p, q, prior = a; L = look.fit_look(q, p["bed"], p["shorts"], prior); s = lambda m, r: cv2.GaussianBlur(m.astype(np.float32), (0, 0), r); k = p["k"]; o = look.grade(p["x"], {k: L}, {k: 1.}, s(p["diver"], .8), look.solid(p["bed"]*1., p["diver"], 8), s(p["shorts"], .8)); e0, e = de(p["x"], p["y"]), de(o, p["y"])
    return k, L, f"photo {k}: correlation {p['cc']:.2f} | dE00 raw > graded " + ", ".join(f"{n} {e0[m].mean():.1f} > {e[m].mean():.1f}" for n, m in classes(p).items() if m.sum() > 200) + f" | all {e0.mean():.1f} > {e.mean():.1f}"

def looks():
    import look; Z = parallel(_prep, [1, 2, 3, 4, 5]); prior = look.common([q for p, q in Z if p["k"] < 5]); F = parallel(_fit, [(p, q, prior if p["k"] < 5 else (None, None)) for p, q in Z]); pickle.dump({k: L for k, L, _ in F}, open(WORK/"looks.pkl", "wb")); stale("graded"); print("\n".join(r for *_, r in F))

# ---- camera ------------------------------------------------------------------------------------------------------------------------------
def camera():
    R = np.load(WORK/"track.npz")["R"]; at = lambda c: np.interp(plan.U, R[:, 0], np.cumsum(R[:, c])); B = dict(plan.BOX)
    B.update({int(f.stem): b for f in sorted((WORK/"sam").glob("[0-9]*.npz")) for b in [box_of(np.load(f))] if b is not None})
    w, C, a, _ = plan.camera(np.stack([at(1), at(2)], 1), B, at(3)); old = np.load(WORK/"cam.npz") if (WORK/"cam.npz").exists() else None; inside = {}
    if old is None or np.abs(old["C"]-C).max()+np.abs(old["w"]-w).max()+4000*np.abs(old["a"]-a).max() > .5: np.savez(WORK/"cam.npz", w=w, C=C, a=a); stale("crop", "graded")
    for f in sorted((WORK/"sam").glob("[0-9]*.npz")):
        i = int(f.stem); z = np.load(f); cb = z["cb"]; y, x = np.nonzero(z["diver"] > 127); X = cb[0]+(x+.5)*(cb[2]-cb[0])/288; Y = cb[1]+(y+.5)*(cb[3]-cb[1])/288; g = lambda v: np.interp(i, plan.U, v); dx, dy = X-g(C[:, 0]), Y-g(C[:, 1]); c, s = np.cos(g(a)), np.sin(g(a)); inside[i] = float(((np.abs(c*dx+s*dy) < g(w)/2) & (np.abs(-s*dx+c*dy) < g(w)*OH/OW/2)).mean()) if len(x) else 0.
    v = np.array(list(inside.values()) or [0.]); print(f"crop {w.min():.0f}-{w.max():.0f} px wide, angle up to {np.degrees(np.abs(a).max()):.1f} deg | share of the diver inside: mean {v.mean():.3f}, below .9 in {(v < .9).sum()} of {len(v)} pictures, lowest", sorted((round(q, 2), i) for i, q in inside.items())[:6])

def grid(i, ow=OW, oh=OH):
    """positions (3840 px units) of the output pixels when source frame i is looked at through its own camera, and their spacing"""
    z = np.load(WORK/"cam.npz"); g = lambda v: float(np.interp(i, plan.U, v)); s = g(z["w"])/ow; c, q = np.cos(g(z["a"])), np.sin(g(z["a"])); x, y = np.meshgrid((np.arange(ow)+.5-ow/2)*s, (np.arange(oh)+.5-oh/2)*s); return (g(z["C"][:, 0])+c*x-q*y).astype(np.float32), (g(z["C"][:, 1])+q*x+c*y).astype(np.float32), s

def view(f, X, Y, s):
    """the source picture on that grid: ONE Lanczos resampling, with just enough blur against aliasing"""
    k = meta()["scale"]; x, y = X*k-.5, Y*k-.5; r = s*k; x0, y0 = max(int(x.min())-8, 0), max(int(y.min())-8, 0); z = f[y0:int(y.max())+9, x0:int(x.max())+9].astype(np.float32)/(65535 if f.dtype == np.uint16 else 255)
    if r > 1.02: z = cv2.GaussianBlur(z, (0, 0), .42*np.sqrt(r*r-1))
    return np.clip(cv2.remap(z, (x-x0).astype(np.float32), (y-y0).astype(np.float32), cv2.INTER_LANCZOS4 if r < 3 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0, 1)

# ---- pictures ----------------------------------------------------------------------------------------------------------------------------
def _crops(ids):
    """denoised picture of the virtual camera; for the blurred parts also three small gray ones for the optical flow"""
    import denoise; cv2.setNumThreads(1); blurred = used()[1]; last = meta()["n"]-1; j, buf, tau = 0, {}, []
    gray = lambda n, i: (cv2.cvtColor(view(buf[n], *grid(n, OW//4, OH//4)), cv2.COLOR_RGB2GRAY)*255+.5).astype(np.uint8)
    for n, f in read(ids[0]-2, min(ids[-1]+3, last+1), deep=True):
        buf[n] = f
        while j < len(ids) and min(ids[j]+2, last) <= n:
            i = ids[j]; G = grid(i); x, t = denoise.clean(view(buf[i], *G), [(k, view(buf[i+k], *G)) for k in (-2, -1, 1, 2) if i+k in buf]); tau.append(t)
            if i in blurred: np.savez(WORK/f"crop/{i:04d}_flow.npz", now=gray(i, i), before=gray(i-1, i), after=gray(i+1, i))
            save(WORK/f"crop/{i:04d}.npy", x); j += 1
        for q in [q for q in buf if j >= len(ids) or q < ids[j]-2]: del buf[q]
    return tau

def crops():
    folder("crop"); todo = [i for i in used()[0] if not (WORK/f"crop/{i:04d}.npy").exists()]; J = []
    for i in todo:
        if J and i-J[-1][-1] < 12 and len(J[-1]) < 24: J[-1].append(i)
        else: J.append([i])
    t0 = time.time(); t = sum(parallel(_crops, J), []); print(f"{len(todo)} pictures, {time.time()-t0:.0f} s, robust scale of the denoiser {np.mean(t) if t else 0:.4f}")

def _grade(i):
    import look, mask as MK, torch; torch.set_num_threads(1); cv2.setNumThreads(1); L = pickle.load(open(WORK/"looks.pkl", "rb")); lv = np.load(WORK/"track.npz")["level"]; x = load(WORK/f"crop/{i:04d}.npy"); X, Y, s = grid(i); diver, sh, bed, q = masks_at(i, X, Y); q /= s; k = plan.W/1060/s; t = i/FPS
    a = MK.edge(diver, q); sh = MK.edge(sh, q)*a; bed = look.solid(bed, a > .3, 8*k); W, Wb = plan.weights(t), plan.weights(t, "bed"); o = look.develop(x, L, W, Wb, a, bed, sh, k, lv[i], lv[0], lv[60], plan.weights(t, "diver")); save(WORK/f"graded/{i:04d}.npy", o)
    ring = cv2.dilate((a > .05).astype(np.uint8), np.ones((7, 7), np.uint8)) & (1-cv2.erode((a > .95).astype(np.uint8), np.ones((7, 7), np.uint8))); m = np.where(ring > 0, .3, np.maximum(np.maximum(a, bed), .35)); cv2.imwrite(str(WORK/f"graded/{i:04d}_sharp.png"), (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)*255).astype(np.uint8))
    l, r = look.lab(o), look.lab(x); d = cv2.distanceTransform((a < .05).astype(np.uint8), cv2.DIST_L2, 5)/k; md = lambda v, m, n=2000: np.median(v[m], 0).round(1).tolist() if m.sum() > n else None; big = OW*OH//50; n, f = (d > 3) & (d < 8), (d > 14) & (d < 24)
    st = dict(i=i, water=md(l, (a < .02) & (bed < .1), big), seabed=md(l, (a < .02) & (bed > .9), big), skin=md(l, look.skin(l, a, sh) > .6), shorts=md(l, (sh > .9) & (a > .9)), halo=[round(float(np.median(v[..., 0][n])-np.median(v[..., 0][f])), 1) for v in (r, l)] if n.sum() > 400 and f.sum() > 400 else None, bed=round(float(bed.mean()), 3), area=round(float(a.mean()), 4)); (WORK/f"graded/{i:04d}.json").write_text(json.dumps(st)); return i

def grade():
    folder("graded"); todo = [i for i in used()[0] if not (WORK/f"graded/{i:04d}.json").exists()]; t0 = time.time(); parallel(_grade, todo); print(len(todo), "pictures", round(time.time()-t0), "s"); report()

def report():
    """class medians along the clip; large jumps between neighbours mean a mask or a look that flickers"""
    S = [json.loads((WORK/f"graded/{i:04d}.json").read_text()) for i in used()[0]]
    for n in ("water", "seabed", "skin", "shorts"):
        q = [(s["i"], np.array(s[n])) for s in S if s[n]]; j = sorted(((float(np.linalg.norm(b-a)), i, k) for (i, a), (k, b) in zip(q, q[1:]) if k-i <= 8), reverse=True)[:3]; print(f"{n:7s} largest steps between neighbouring pictures (dE, from, to):", [(round(a, 1), i, k) for a, i, k in j])
    h = [(s["halo"][1]-s["halo"][0], s["i"]) for s in S if s["halo"]]; print("halo: ring around the diver, graded minus raw L*:", "largest", [(round(a, 1), i) for a, i in sorted(h, key=lambda v: -abs(v[0]))[:5]])

# ---- film --------------------------------------------------------------------------------------------------------------------------------
_net = None
def picture(j):
    """finished output frame j before sharpening, and its sharpening weight"""
    global _net; t = T[j]; sh = lambda i: cv2.imread(str(WORK/f"graded/{i:04d}_sharp.png"), 0).astype(np.float32)/255
    if t[0] == "real": return load(WORK/f"graded/{t[1]:04d}.npy"), sh(t[1])
    if t[0] == "mean":
        import shutter; z = np.load(WORK/f"crop/{t[2]:04d}_flow.npz"); return shutter.shutter(load(WORK/f"graded/{t[2]:04d}.npy"), z["now"], z["before"], z["after"], float(plan.STEP[j])), sh(t[2])
    import rife, torch; torch.set_num_threads(1); _net = _net or rife.RIFE(); _, a, b, f = t; A, B = [load(WORK/f"graded/{i:04d}.npy") for i in (a, b)]; return rife.match_detail(_net.between(A, B, f), A, B, f), (1-f)*sh(a)+f*sh(b)

def sharpen(x, m):
    K = np.array([.2126, .7152, .0722], np.float32); y = (x@K).astype(np.float32); d = y-cv2.GaussianBlur(y, (0, 0), SIGMA); d = np.sign(d)*np.maximum(np.abs(d)-.003, 0); n = np.ones((3, 3), np.uint8); s = np.clip(y+AMOUNT*d*m, cv2.erode(y, n)-.012, cv2.dilate(y, n)+.012); return np.clip(x+(s-y)[..., None], 0, 1)

def _film(j):
    """one frame as 8 bit 4:2:0 (chroma sited left), with fine grain and dither against banding in the water"""
    cv2.setNumThreads(1); x, m = picture(j); x = sharpen(x, m); g = np.random.default_rng(7000+j); Y = (x@np.array([.2126, .7152, .0722], np.float32)).astype(np.float32); r = g.standard_normal(Y.shape, dtype=np.float32); r = .65*r+.7*cv2.GaussianBlur(r, (0, 0), .7); tp = lambda s: g.random(s, dtype=np.float32)-g.random(s, dtype=np.float32)
    o = [np.clip(np.rint(16+219*Y+GRAIN*r+.5*tp(Y.shape)), 16, 235).astype(np.uint8)]
    for c in (128+112*(x[..., 2]-Y)/(1-.0722), 128+112*(x[..., 0]-Y)/(1-.2126)): c = cv2.sepFilter2D(c.astype(np.float32), -1, np.array([.25, .5, .25], np.float32), np.array([.5, .5], np.float32), anchor=(1, 0))[::2, ::2]; o.append(np.clip(np.rint(c+tp(c.shape)), 16, 240).astype(np.uint8))
    return b"".join(a.tobytes() for a in o)

def finish():
    OUT.parent.mkdir(parents=True, exist_ok=True); t0 = time.time(); J = outs(); cs = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{OW}x{OH}", "-r", "30", "-color_range", "tv", "-colorspace", "bt709", "-i", "-", "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", str(CRF), "-preset", "slow", "-maxrate", "40M", "-bufsize", "80M",
                          "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv", *cs, "-r", "30", "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)
    with pool() as P:
        for k in range(0, len(J), 40):
            for b in P.map(_film, J[k:k+40]): p.stdin.write(b)
    p.stdin.close(); print("encoder", p.wait(), OUT, round(OUT.stat().st_size/1e6, 1), "MB,", round(time.time()-t0), "s")

# ---- check -------------------------------------------------------------------------------------------------------------------------------
BANDS = ((.6, 1.5), (1.5, 4), (4, 12), (12, 40))
def _match(a):
    """decoded output frame against the photo, on the pixels of the photo"""
    import look; k, f = a; cv2.setNumThreads(1); p = pair(k); z = np.load(WORK/"cam.npz"); g = lambda v: float(np.interp(p["i"], plan.U, v)); s = g(z["w"])/OW; dx, dy = p["X"]-g(z["C"][:, 0]), p["Y"]-g(z["C"][:, 1]); c, q = np.cos(g(z["a"])), np.sin(g(z["a"])); u, v = (c*dx+q*dy)/s+OW/2-.5, (-q*dx+c*dy)/s+OH/2-.5; r = plan.W/1060/s
    ok = look.erode((u > 4) & (u < OW-5) & (v > 4) & (v < OH-5), 6); o = cv2.remap(cv2.GaussianBlur(f.astype(np.float32)/255, (0, 0), .42*np.sqrt(max(r*r-1, .01))), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LANCZOS4); o = np.clip(o, 0, 1); e = de(o, p["y"]); lo, lr = look.lab(o), look.lab(p["y"]); R = []
    fr = ok.astype(np.float32); nb = lambda l, s: cv2.GaussianBlur(l[..., 0]*fr, (0, 0), s)/np.maximum(cv2.GaussianBlur(fr, (0, 0), s), 1e-3)
    def band(l, m, b): d = nb(l, b[0])-nb(l, b[1]); return float(np.sqrt((d[m]**2).mean()))
    for n, m in classes(p).items():
        m = m & ok
        if m.sum() > 400: R.append(f"   {n:7s} dE00 {e[m].mean():.2f} | Lab ours {np.median(lo[m], 0).astype(float).round(1).tolist()} photo {np.median(lr[m], 0).astype(float).round(1).tolist()} | local contrast ours/photo "+" ".join(f"{band(lo, m, b)/max(band(lr, m, b), 1e-3):.2f}" for b in BANDS))
    yy, xx = np.nonzero(ok); h = np.hstack([(np.where(ok[..., None], x, .5)[yy.min():yy.max()+1, xx.min():xx.max()+1]*255).astype(np.uint8) for x in (p["x"], o, p["y"])]); cv2.imwrite(str(WORK/f"check_photo{k}.jpg"), h[..., ::-1], [1, 92]); return f"photo {k} = output frame {int(np.flatnonzero(plan.U == p['i'])[0])}: whole picture dE00 {e[ok].mean():.2f}, 95 % below {np.percentile(e[ok], 95):.1f}\n"+"\n".join(R)

def check():
    q = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(OUT)], capture_output=True, text=True).stdout); v = q["streams"][0]; print({k: v.get(k) for k in ("codec_name", "profile", "width", "height", "pix_fmt", "r_frame_rate", "nb_read_frames", "duration", "color_space", "color_range")}, "| streams", [s["codec_type"] for s in q["streams"]], "|", round(int(q["format"]["bit_rate"])/1e6, 1), "Mbit/s")
    J = outs(); refs = {j: k for k, i in plan.REF.items() for j in np.flatnonzero(plan.U == i)[:1].tolist() if j in J}; p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(OUT), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=1 << 24); keep, tiles, jit, prev = [], [], [], None; every = max(1, round(len(J)/25))
    for n, j in enumerate(J):
        f = np.frombuffer(p.stdout.read(OW*OH*3), np.uint8).reshape(OH, OW, 3); g = cv2.cvtColor(cv2.resize(f, (OW//2, OH//2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if j in refs: keep.append((refs[j], f.copy()))
        if n % every == 0 and len(tiles) < 25: b = cv2.resize(f, (216, 384), interpolation=cv2.INTER_AREA)[..., ::-1].copy(); cv2.putText(b, f"{j/30:.2f}s x{plan.STEP[j]/2:g}", (6, 18), 0, .5, (255, 255, 255), 1); tiles.append(b)
        if prev is not None and j-prev[0] == 1:
            i = plan.U[j-1]; z = np.load(WORK/"cam.npz"); s = z["w"][j-1]/(OW//2); x0, y0, x1, y1 = [(b-c)/s+o for b, c, o in zip(plan.box_at(i), [*z["C"][j-1]]*2, [OW//4, OH//4]*2)]; jit.append((j, *(2*v for v in plan.drift(prev[1], g, (x0-20, y0-20, x1+20, y1+20), .62))))
        prev = (j, g)
    p.stdout.close(); p.wait(); print("\n".join(parallel(_match, keep))); report()
    A = np.array(jit, float).reshape(-1, 3); at = 0; print("steadiness: how much the background motion changes from one frame to the next, px (the first 2 s are too dark to measure well)")
    for s, n in plan.RUNS:
        B = A[(A[:, 0] > at+1) & (A[:, 0] <= at+n)]; at += n; d = np.diff(B[:, 1:], axis=0)[np.diff(B[:, 0]) == 1]; d = d[np.isfinite(d).all(1)]
        if len(d) > 6: print(f"   out {(at-n)/30:5.2f}-{at/30:5.2f} s x{s/2:g}: rms x {np.sqrt((d[:, 0]**2).mean()):.1f} y {np.sqrt((d[:, 1]**2).mean()):.1f} | largest {np.abs(d).max():.0f}")
    while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(WORK/"check_time.jpg"), np.vstack([np.hstack(tiles[a:a+5]) for a in range(0, len(tiles), 5)]), [1, 92]); edges(); print("look at", WORK/"check_time.jpg", WORK/"check_edges*.jpg", WORK/"check_photo*.jpg")

def edges(frames=None, n=12):
    """mask outline on the raw picture beside the graded one, 1:1 around the diver, for the pictures where a mask is most likely to fail"""
    ids = used()[0]; want = frames or [210, 240, 270, 480, 720, 1200, 1260, 1350, 1710, 1980, 2040, 2190, 2250]; pick = sorted({min(ids, key=lambda i: abs(i-w)) for w in want})[:n]
    for c in range(0, len(pick), 3):
        S = []
        for i in pick[c:c+3]:
            X, Y, s = grid(i); diver, _, _, q = masks_at(i, X, Y); x, o = [(load(WORK/f"{d}/{i:04d}.npy")*255).astype(np.uint8)[..., ::-1].copy() for d in ("crop", "graded")]; y, u = np.nonzero(diver > .5); k, _ = cv2.findContours((diver > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(x, k, -1, (0, 255, 255), 2); cy = int(np.clip((y.min()+y.max())/2 if len(y) else OH/2, 480, OH-480)); b = np.hstack([x, o])[cy-480:cy+480]; cv2.putText(b, f"f{i} {i/FPS:.2f}s", (12, 40), 0, 1.2, (255, 255, 255), 2); S.append(cv2.resize(b, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(WORK/f"check_edges{c//3}.jpg"), np.vstack(S), [1, 92])

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    globals()[sys.argv[1]](*sys.argv[2:])
