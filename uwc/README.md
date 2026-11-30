# uwc — SAM 3.1 masked, reference-matched underwater cinematic grade

Pipeline used for `output/UNDERWATER_CINEMATIC_FINAL_1080P_H264.mp4` (CPU-only; SAM 3.1 through the repo's CPU port).

| Stage | Module |
|---|---|
| SAM 3.1 text detection on anchor frames | `seg_anchors.py`, `seg_stick.py` (stick: geometric seed + SAM point prompts) |
| per-frame SAM 3.1 detection of the diver | `seg_detect.py` |
| bidirectional SAM 3.1 tracking between anchors (tracker-only mode) | `seg_track.py`, `samtool.py` |
| fusion, forward/backward + optical-flow validation | `seg_fuse.py`, `flow.py` |
| temporal gap-fill of small parts | `seg_gapfill.py` |
| final class masks (vote of tracker + detections, appearance guards) | `seg_final.py` |
| reference-matched colour model, per scene look (B/A/C) and class (water/skin/gear/hair) | `colormodel.py`, `fit_looks.py`, `skin_warm.py` |
| matte refinement, per-frame grade, encode | `matte.py`, `grade.py`, `render.py` |
| quality control | `qc.py` |

The video is one take with three looks that match the three reference images: B (backlit surface, frame 0),
A (seabed, frame 113), C (overhead, frame 296). Looks are blended with fixed smooth weights over time.
