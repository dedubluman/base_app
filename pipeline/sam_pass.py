#!/usr/bin/env python3
"""Chunked, resumable SAM 3.1 video pass (CPU, float32).

Prompt on each chunk's first frame = text + positive box, then propagate.
Chunks overlap; the diver instance is matched across chunks by IoU.
Outputs: out_dir/NNNNN.png (0/255, at the input-frame resolution) and meta.json
    python -m pipeline.sam_pass --frames work/sam_in_A --out work/masks_A --text person
"""
import argparse, gc, json, sys, time, shutil
from pathlib import Path
import numpy as np, cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def mask_box_norm(m, pad=0.03):
    ys, xs = np.nonzero(m)
    h, w = m.shape
    x0, x1, y0, y1 = xs.min() / w, (xs.max() + 1) / w, ys.min() / h, (ys.max() + 1) / h
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(1, x1 + pad), min(1, y1 + pad)
    return [x0, y0, x1 - x0, y1 - y0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--text", default="person")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--overlap", type=int, default=4)
    ap.add_argument("--box-json", type=Path, default=None, help="{frame: [x,y,w,h] normalised}")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default=None, help="comma list of frame ranges a-b to (re)run as extra chunks")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    from pipeline.sam_cpu_fp32 import load_predictor
    files = sorted(a.frames.glob("*.jpg"))
    n = len(files)
    h, w = cv2.imread(str(files[0])).shape[:2]
    a.out.mkdir(parents=True, exist_ok=True)
    boxes_given = {int(k): v for k, v in json.loads(a.box_json.read_text()).items()} if a.box_json else {}
    meta_f = a.out / "meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"frames": {}, "done_chunks": []}

    chunks, s = [], 0
    while True:
        e = min(n, s + a.chunk)
        chunks.append((s, e))
        if e == n:
            break
        s = e - a.overlap
    print(f"[pass] {n} frames {w}x{h}, chunks {chunks}", flush=True)

    t0 = time.time()
    pred = load_predictor(REPO)
    print(f"[pass] model loaded {time.time()-t0:.0f}s", flush=True)

    def load_mask(i):
        p = a.out / f"{i:05d}.png"
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127 if p.exists() else None

    for ci, (cs, ce) in enumerate(chunks):
        key = f"{cs}-{ce}"
        if key in meta["done_chunks"]:
            continue
        tc = time.time()
        cdir = REPO / "work" / "cache" / f"chunk_{a.out.name}"
        shutil.rmtree(cdir, ignore_errors=True); cdir.mkdir(parents=True)
        for i in range(cs, ce):
            (cdir / f"{i-cs:05d}.jpg").symlink_to(files[i].resolve())
        sid = pred.handle_request({"type": "start_session", "resource_path": str(cdir)})["session_id"]
        # --- first-frame prompt: text + box
        prev = load_mask(cs) if cs > 0 else None
        if cs in boxes_given:
            box = boxes_given[cs]
        elif prev is not None and prev.any():
            box = mask_box_norm(prev)
        else:   # very first chunk, no box yet: text-only detection supplies it
            r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.text})
            o = r["outputs"]
            bx = np.asarray(o["out_boxes_xywh"])[0].tolist()
            print(f"[pass] text-only detection box on frame {cs}: {bx} prob {np.asarray(o['out_probs']).tolist()}", flush=True)
            box = bx
        r = pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": a.text,
                                 "bounding_boxes": [box], "bounding_box_labels": [1]})
        per_obj, probs, boxes = {}, {}, {}
        for resp in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid}):
            fi = cs + int(resp["frame_index"]); out = resp["outputs"]
            pr = list(out.get("out_probs", [])) or [None] * len(out["out_obj_ids"])
            bb = np.asarray(out.get("out_boxes_xywh", np.zeros((len(out["out_obj_ids"]), 4))))
            for oid, m, p, b in zip(out["out_obj_ids"], out["out_binary_masks"], pr, bb):
                per_obj.setdefault(int(oid), {})[fi] = np.asarray(m) > 0
                probs.setdefault(int(oid), {})[fi] = None if p is None else float(p)
                boxes.setdefault(int(oid), {})[fi] = [float(x) for x in b]
        pred.handle_request({"type": "close_session", "session_id": sid})
        if not per_obj:
            print(f"[pass] chunk {key}: NO objects", flush=True)
            continue
        # choose the diver instance: continuity with the previous chunk, else biggest total area
        def score(oid):
            fr = per_obj[oid]
            if prev is not None:
                return iou(fr.get(cs, np.zeros_like(prev)), prev)
            return sum(int(m.sum()) for m in fr.values())
        chosen = max(per_obj, key=score)
        for i in range(cs, ce):
            m = per_obj[chosen].get(i)
            if m is None:
                m = np.zeros((h, w), bool)
            if prev is not None and i < cs + a.overlap // 2:
                continue   # keep previous chunk's mask in the first half of the overlap
            cv2.imwrite(str(a.out / f"{i:05d}.png"), m.astype(np.uint8) * 255)
            meta["frames"][str(i)] = {"chunk": ci, "obj": chosen, "prob": probs[chosen].get(i),
                                      "box": boxes[chosen].get(i), "area": int(m.sum())}
        meta["done_chunks"].append(key)
        meta_f.write_text(json.dumps(meta))
        import psutil
        print(f"[pass] chunk {key} objs {sorted(per_obj)} -> {chosen} score {score(chosen):.2f} "
              f"{time.time()-tc:.0f}s rss {psutil.Process().memory_info().rss/2**30:.1f}GB", flush=True)
        del per_obj; gc.collect()
    print("[pass] done", flush=True)


if __name__ == "__main__":
    main()
