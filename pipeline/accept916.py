"""Acceptance of the delivered mp4, measured on its decoded frames.
   python -m pipeline.accept916 --file | --refs | --clip k n | --join n | --pics dir k n [--frames a,b] | --margins
   file : stream facts;  refs : A, B, C against the photos (check916);  clip : spill, repeated frames, colour steps, crop margins on every frame"""
import argparse, json, subprocess
import numpy as np, cv2
from .common import *
from . import plan as PL, tested as TS, masks as MK, alpha916 as AL, check916 as CK
from .sheet916 import MP4, OW, OH, decoded
J = {rk: [j for j, o in enumerate(PL.tm()["out"]) if o["s"][0][:2] == [ANCHORS[rk]] * 2 and o["s"][0][2] == 0][0] for rk in (1, 2, 3)}


def file_facts():
    q = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(MP4)], capture_output=True, text=True).stdout); v = [s for s in q["streams"] if s["codec_type"] == "video"]; a = [s for s in q["streams"] if s["codec_type"] == "audio"]; s = v[0]
    print({k: s.get(k) for k in ("codec_name", "profile", "width", "height", "pix_fmt", "r_frame_rate", "avg_frame_rate", "nb_read_frames", "duration", "color_space", "color_primaries", "color_transfer", "color_range")}, "| video streams", len(v), "audio streams", len(a), "| size MB", round(int(q["format"]["size"]) / 1e6, 1)); ok = s["codec_name"] == "h264" and (s["width"], s["height"]) == (OW, OH) and s["r_frame_rate"] == s["avg_frame_rate"] == "30/1" and int(s["nb_read_frames"]) == 600 and abs(float(s["duration"]) - 20) < 1e-3 and not a and len(v) == 1; print("FILE", "PASS" if ok else "FAIL")


def refs(): js = [J[rk] for rk in (1, 2, 3)]; [CK.measure(im.astype(np.float32) / 255, rk) for rk, im in zip((1, 2, 3), decoded(js))]


def al(j):
    """his alpha in output frame j: of the picture, or of both neighbours of a synthetic frame"""
    a, b, f = PL.tm()["out"][j]["s"][0]; g = lambda i: cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0); r = lambda x: np.zeros((OH, OW), np.uint8) if x is None else x; return r(g(a)) if f == 0 else np.maximum(r(g(a)), r(g(b)))


def spill(L, a, i, t):
    """connected areas >= 150 px with a* > 0 and b* > 0 outside his alpha, within 300 px of it, seabed excluded: [(px, x, y)]"""
    s = 2; o = cv2.resize((a > 8).astype(np.uint8), (OW // s, OH // s), interpolation=cv2.INTER_NEAREST); d = cv2.resize(cv2.distanceTransform(1 - o, cv2.DIST_L2, 5) * s, (OW, OH), interpolation=cv2.INTER_LINEAR); q = (d > 1.5) & (d < 300) & (L[..., 1] > 0) & (L[..., 2] > 0)
    if t >= 16.2:
        m, cb = MK.bed288(i)
        if m is not None: X, Y = AL.src_xy(AL.cam(i)); q &= ~(cv2.dilate((AL.from288(m, cb.astype(float), X, Y) > .3).astype(np.uint8), MK.ELL(6)) > 0)
    c, _, st, ce = cv2.connectedComponentsWithStats(q.astype(np.uint8)); return [(int(st[z, 4]), int(ce[z, 0]), int(ce[z, 1])) for z in range(1, c) if st[z, 4] >= 150]


def pics(d, k, n, fr=None):
    """spill test on the graded pictures themselves (before the ramp)"""
    R = {}
    for i in (fr or [i for i in PL.used() if (WORK / d / f"{i:04d}.png").exists() and i / PL.FPS < PL.GONE])[k::n]:
        a = cv2.imread(str(AL.OUT / f"{i:04d}.png"), 0)
        if a is not None and a.max() > 127: R[i] = spill(TS.lab(cv2.GaussianBlur(load16(WORK / d / f"{i:04d}.png"), (0, 0), 1.)), a, i, i / PL.FPS)
    print(f"spill on {len(R)} pictures:", "PASS" if not any(R.values()) else {i: v[:4] for i, v in R.items() if v}, flush=True)


def margins():
    """side margins of his body (alpha without the stick below the ring) in every picture until the whip, in % of the crop width; "source" = the crop
    already touches the border of the source on that side"""
    R = []
    for i in PL.used():
        t = i / PL.FPS; p = AL.OUT / f"{i:04d}.png"
        if t > 19.35 or not p.exists(): continue
        a = cv2.imread(str(p), 0) > 127; M = AL.cam(i); f = WORK / "stick" / f"{i:04d}.json"
        if f.exists(): X, Y = AL.src_xy(M); q = json.loads(f.read_text()); a &= ~((Y > q["ring"] - 10) & (X > MK.edge_x(q, "left", Y) - 45) & (X < MK.edge_x(q, "right", Y) + 45))
        n, lab, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8)); a = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 1500]); x = np.flatnonzero(a.sum(0) > 6)
        if len(x): e = AL.sc(M) * OW; R.append((i, t, 100 * x[0] / OW, 100 * (OW - 1 - x[-1]) / OW, M[0, 2] < 4, M[0, 2] + e > PL.FW - 4))
    bad = [(i, round(t, 2), round(l, 1), round(r, 1), "source" if (l < 3 and sl) or (r < 3 and sr) else "") for i, t, l, r, sl, sr in R if min(l, r) < 3]; L = np.array([(r[1], r[2], r[3]) for r in R]); print(f"margins on {len(R)} pictures: below 3 %: {len(bad)}, of them at the border of the source {sum(b[4] == 'source' for b in bad)}", bad[:: max(len(bad) // 16, 1)])
    for a, b in ((0, .7), (.7, 2.5), (2.5, 6), (6, 13.8), (13.8, 16.3), (16.3, 17.4), (17.4, 19.35)):
        q = L[(L[:, 0] >= a) & (L[:, 0] < b)]
        if len(q): m = np.minimum(q[:, 1], q[:, 2]); fit = q[:, 1] + q[:, 2] >= 6; print(f"   t {a}-{b}: smallest margin left {q[:, 1].min():.1f} %, right {q[:, 2].min():.1f} % | {len(q)} pictures, in {int(fit.sum())} the prescribed width leaves 3 % on both sides: smallest margin there {m[fit].min() if fit.any() else np.nan:.2f} %, below 3 % in {int((m[fit] < 3).sum())}, below 2.5 % in {int((m[fit] < 2.5).sum())} | in the other {int((~fit).sum())} he is shifted off the centre by at most {np.abs(q[~fit, 1] - q[~fit, 2]).max() / 2 if (~fit).any() else 0:.1f} %")


def clip(k, n):
    """every decoded frame of a share of the clip"""
    N = len(PL.tm()["out"]); idx = np.array_split(np.arange(N), n)[k]; p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(idx[0] - .5, 0) / 30:.5f}", "-i", str(MP4), "-frames:v", str(len(idx)), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=OW * OH * 3); R = []; T = PL.tm()["out"]; E = MK.ELL
    for j in idx:
        x = np.frombuffer(p.stdout.read(OW * OH * 3), np.uint8).reshape(OH, OW, 3).astype(np.float32) / 255; L = TS.lab(cv2.GaussianBlur(x, (0, 0), 1.)); a = al(j); t = T[j]["u"] / PL.FPS; r = dict(j=int(j), t=t); him = a > 127
        if him.any(): r["spill"] = spill(L, a, T[j]["s"][0][0], t)
        far = cv2.dilate((a > 8).astype(np.uint8), E(12)) == 0; r["bg"] = L[far][::7].mean(0).tolist(); r["small"] = cv2.resize(x, (90, 160), interpolation=cv2.INTER_AREA).mean(-1).round(4).tolist(); R.append(r)
    p.kill(); (WORK / f"accept_{k}.json").write_text(json.dumps(R)); print("clip", k, len(R))


def join(n):
    R = sorted((r for k in range(n) for r in json.loads((WORK / f"accept_{k}.json").read_text())), key=lambda r: r["j"]); sp = [(r["j"], round(r["t"], 2), r["spill"][:3]) for r in R if r.get("spill")]; S = np.array([r["small"] for r in R]); d = np.abs(np.diff(S, axis=0)).mean((1, 2)) * 255; bg = np.array([r["bg"] for r in R]); t = np.array([r["t"] for r in R]); st = np.linalg.norm(np.diff(bg, axis=0), axis=1)
    print(f"{len(R)} frames | SPILL {'PASS' if not sp else 'FAIL'}: frames with spill {len(sp)} {sp[:12]}"); print(f"REPEATED FRAMES {'PASS' if d.min() > .02 else 'CHECK'}: smallest change between neighbours {d.min():.3f} code values at frame {int(d.argmin())}, median {np.median(d):.2f}")
    print("COLOUR STEPS of the background (Lab units per frame): median %.2f, p99 %.2f;" % (np.median(st), np.percentile(st, 99)), {x: round(float(st[np.abs(t[1:] - x) < .12].max()), 2) for x in (3.5, 15.1, 16.2, 17.4, 19.3, 20, 20.6)}, "largest", [(round(t[z + 1], 2), round(st[z], 2)) for z in np.argsort(-st)[:6]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--file", action="store_true"); ap.add_argument("--margins", action="store_true"); ap.add_argument("--refs", action="store_true"); ap.add_argument("--clip", nargs=2, type=int); ap.add_argument("--join", type=int); ap.add_argument("--pics", nargs=3); ap.add_argument("--frames"); a = ap.parse_args(); cv2.setNumThreads(1)
    if a.file: file_facts()
    if a.margins: margins()
    if a.refs: refs()
    if a.clip: clip(*a.clip)
    if a.join: join(a.join)
    if a.pics: pics(a.pics[0], int(a.pics[1]), int(a.pics[2]), [int(v) for v in a.frames.split(",")] if a.frames else None)
