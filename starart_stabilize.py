#!/usr/bin/env python3
"""Step 3: temporal stabilisation of the raw SAM mattes + diagnostics.

    python starart_stabilize.py --input inputs/player_export.mov
Reads  masks/<stem>__sa/{starfish,artifact}/<frame>.png (+ optional detector keyframes in det/)
Writes masks/<stem>__sa/final/{starfish,artifact}/<frame>.png (8-bit soft alpha, source res)
       out/diag/{report.json, contact_*.jpg, area_<obj>.png}
"""
from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
import cv2, numpy as np
from starart import stabilize as S

REPO = Path(__file__).resolve().parent
OBJS = {"starfish": dict(keep="largest", fill=False, close=2),
        "artifact": dict(keep="largest", fill=True, close=3)}


def read_frames_small(video, w, h):
    """All frames at 1/4 res gray via ffmpeg (for optical flow)."""
    sw, sh = w // S.FS, h // S.FS
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough",
                          "-vf", f"scale={sw}:{sh}:flags=area,format=gray", "-f", "rawvideo", "-"],
                         check=True, capture_output=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, sh, sw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "out")
    ap.add_argument("--objects", default="starfish,artifact")
    a = ap.parse_args()
    stem = a.input.stem
    root = REPO / "masks" / f"{stem}__sa"
    frames_dir = REPO / ".cache" / f"sam_frames_{stem}"
    n = len(list(frames_dir.glob("*.jpg")))
    h, w = cv2.imread(str(frames_dir / "00000.jpg"), 0).shape
    grays = read_frames_small(a.input, w, h)
    assert len(grays) == n, (len(grays), n)
    flows = S.Flows(grays, (h, w))
    diag_dir = a.out / "diag"; diag_dir.mkdir(parents=True, exist_ok=True)
    report = {"frames": n, "objects": {}}
    final = {}
    for name, cfg in ((k, v) for k, v in OBJS.items() if k in a.objects.split(",")):
        raw = []
        for i in range(n):
            m = cv2.imread(str(root / name / f"{i:05d}.png"), 0)
            raw.append(np.zeros((h, w), bool) if m is None else m > 127)
        # detector keyframes (starfish) are ground truth for drift: override if confident & different
        det_dir = root / "det" / name
        overrides = {}
        if det_dir.exists():
            for p in sorted(det_dir.glob("*.png")):
                i = int(p.stem)
                dm = cv2.imread(str(p), 0) > 127
                if S.iou(raw[i], dm) < 0.85:
                    overrides[i] = S.iou(raw[i], dm); raw[i] = dm
        d = S.diagnose(raw, flows)
        bad = {int(i) for i in np.flatnonzero(d["flag"])}
        # frames adjacent to an override are suspect too (error grows away from the seed)
        alpha = S.temporal_alpha(raw, flows, repair=bad)
        d2 = S.diagnose([x > 0.5 for x in alpha], flows)
        outdir = root / "final" / name; outdir.mkdir(parents=True, exist_ok=True)
        fin, bin_masks = [], []
        for i in range(n):
            al, b = S.cleanup(alpha[i], **cfg)
            al = S.feather(al, 0.5 * w / 1080, shrink=0.0)   # light AA only: render-time refine.py builds the final edge
            fin.append(al); bin_masks.append(b)
            cv2.imwrite(str(outdir / f"{i:05d}.png"), (al * 255 + 0.5).astype(np.uint8))
        d3 = S.diagnose(bin_masks, flows)
        report["objects"][name] = {
            "raw_flagged_frames": sorted(bad), "detector_overrides": {str(k): v for k, v in overrides.items()},
            "raw_min_neighbour_iou": float(d["iou_nb"].min()), "final_min_neighbour_iou": float(d3["iou_nb"].min()),
            "final_max_area_dev": float(d3["area_dev"].max()),
            "final_flagged_frames": [int(i) for i in np.flatnonzero(d3["flag"])],
            "empty_frames": [i for i in range(n) if bin_masks[i].sum() == 0],
            "area": [int(x) for x in d3["area"]], "iou_nb": [round(float(x), 3) for x in d3["iou_nb"]]}
        final[name] = fin
        print(f"[stab] {name}: raw flagged {len(bad)} -> final flagged {len(report['objects'][name]['final_flagged_frames'])}; "
              f"min nb-IoU {d['iou_nb'].min():.2f} -> {d3['iou_nb'].min():.2f}; empty {len(report['objects'][name]['empty_frames'])}", flush=True)
    (diag_dir / "report.json").write_text(json.dumps(report, indent=1))
    if set(final) == set(OBJS):
        contact_sheets(a.input, final, report, diag_dir, n, h, w)


def contact_sheets(video, final, report, diag_dir, n, h, w):
    """Overlay sheets on evenly sampled frames AND on flagged / seam frames."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = REPO / ".cache" / f"sam_frames_{video.stem}"
    sample = list(np.linspace(0, n - 1, 12).astype(int))
    seams = sorted({i for nm in final for i in report["objects"][nm]["raw_flagged_frames"]})[:6]
    for tag, idxs in (("sampled", sample), ("flagged", seams)):
        if not idxs: continue
        cols = 6; rows = (len(idxs) + cols - 1) // cols
        sheet = np.zeros((rows * 400, cols * 225, 3), np.uint8)
        for k, i in enumerate(idxs):
            im = cv2.imread(str(fdir / f"{i:05d}.jpg")).astype(np.float32)
            for nm, col in (("starfish", (255, 0, 255)), ("artifact", (0, 200, 255))):
                al = final[nm][i]
                im = im * (1 - 0.45 * al[..., None]) + 0.45 * al[..., None] * np.array(col, np.float32)
                cs, _ = cv2.findContours((al > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, (255, 255, 0), 3)
            t = cv2.resize(im.clip(0, 255).astype(np.uint8), (225, 400), interpolation=cv2.INTER_AREA)
            cv2.putText(t, str(i), (6, 22), 0, 0.7, (255, 255, 255), 2)
            sheet[(k // cols) * 400:(k // cols + 1) * 400, (k % cols) * 225:(k % cols + 1) * 225] = t
        cv2.imwrite(str(diag_dir / f"contact_{tag}.jpg"), sheet)
    for nm in final:
        fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
        ax[0].plot(report["objects"][nm]["area"]); ax[0].set_ylabel("matte area px")
        ax[1].plot(report["objects"][nm]["iou_nb"]); ax[1].axhline(0.8, color="r", ls="--"); ax[1].set_ylabel("IoU vs flow-warped nb")
        ax[1].set_xlabel("frame"); fig.suptitle(nm); fig.tight_layout(); fig.savefig(diag_dir / f"stability_{nm}.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
