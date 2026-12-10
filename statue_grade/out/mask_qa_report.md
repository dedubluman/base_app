# mask_qa_report

**Status: STOPPED AT THE STEP 0 TIME GATE. The full tracking run was not started, so Steps 2-5 were not done and `graded_video_1080p.mp4` does not exist.**
Step 1 (grade derivation) is complete and its three deliverables are final. This report covers what was measured.

## Environment and source (guardrails)
- `nproc` = 4. `free -h`: 15 GiB RAM, 0 swap, no GPU. CPU has AVX512-BF16 and AMX-BF16.
- Source (copy used; original untouched, sha256 of copy identical): `1232x1078`, H.264 High, `yuv420p` 8-bit, tv range, BT.709 primaries/transfer/matrix, **SDR (not log/HDR)**, no rotation tag, 324 frames, 30000/1001 nominal (29.97) CFR (frame delta 0.033366-0.033367 s), 10.81 s video, AAC stereo 44.1 kHz audio (10.82 s).
- **Aspect ratio is 1.143 (1232x1078), not 16:9.** Per the instructions I would not stretch it; the final render would need a decision from you (see options).
- PyTorch CPU build installed (torch 2.15.0+cpu, Python 3.12 venv, numpy 1.26 as SAM 3 requires). SAM 3.1 checkpoint `sam3.1_multiplex.pt` (3.5 GB) was present from the session start hook and loads fully: the only "Missing keys: [931...]" message in the log comes from an inner tracker sub-model that upstream builds with `strict=False` from the merged checkpoint; the final model load printed no missing/unexpected keys.
- **CPU port disclosure.** Upstream SAM 3.1 video code is CUDA-only. I used the repo's own `shades/sam31_cpu.py`, which builds a *patched copy* of the `sam3` package (device strings, pinned memory, Triton EDT kernel replaced by OpenCV) and leaves the `sam3/` clone untouched. Same model and weights; no other segmentation model was used. A sanity run on SAM's own sample frame found 4 people at p = 0.95-0.97, so the port works.

## Step 0 - benchmark (20 frames, 12 tracked statues, 4 threads)
SAM 3.1 hard-resizes every frame to **1008x1008** before the model sees it (`image_size=1008` in the builder and the frame loader). "Segmentation resolution" therefore changes only input detail, **not compute**:

| input short side | s/frame (propagate) | 20-frame propagate | seed 12 objects | RSS growth |
|---|---|---|---|---|
| 540 px | 29.49 | 589.8 s | 27.0 s | 40 MB/frame |
| 720 px | 30.11 | 602.2 s | 27.3 s | 22 MB/frame |
| 1078 (native) px | 31.24 | 624.9 s | 32.0 s | 29 MB/frame |

(An earlier text-prompt run, where the detector found nothing to track, ran at 5.77 / 5.69 / 5.92 s/frame, so the detector alone is ~19% of the cost; tracking costs ~2.2 s per object per frame.)

Keyframe mask agreement vs native input: 720 px mean IoU 0.947 (min 0.903), 80%->88% boundary pixels within 2 px (0.80 at 540, 0.88 at 720); 540 px mean IoU 0.924 (min 0.859). Same compute, worse outlines, so **chosen: native 1232x1078**.

### Projection (exceeds a reasonable budget -> stopped)
- 324 frames x 31.24 s = **2.8 h** for one pass, before chunk overlap and correction passes.
- RAM is the second limit: ~40 MB/frame growth on top of ~5.6 GB, so ~100-frame chunks fit; the 300-frame chunks suggested in the plan do not fit in 15 GiB.
- Realistic total with 4 chunks, overlaps, and up to 3 correction passes on flagged runs: **about 3.2-3.7 h** of CPU, resumable, but background jobs may be stopped between replies.

## Step 1 - grade derivation (complete)
- **Matching frame: 148** (SSIM 0.9888 at full resolution; next best 0.9655 at frame 149).
- **Alignment** of REF_GRADED (1060x927) to frame 148 resized to the same size: SIFT 568 matches, 415 RANSAC inliers, residual median 0.69 px (rms 1.03); ECC homography refinement on gradient magnitude, correlation 0.861. Independent re-match after ECC: **median displacement 0.79 px, p90 2.13 px, rms 1.82 px** (482 pairs); residual global shift (phase correlation) (0.035, -0.061) px.
- **Statue masks** (keyframe 148, SAM 3.1 point prompts, native input): 12 objects (IDs 2-13), positives from the SAM text candidates plus hand-placed points for the plank (12) and carriage (13), negatives on sand/water and neighbouring statues. IDs are stable for tracking. Image: `keyframe148_statue_masks.jpg`.
  - The object I first labelled 1 (top-left) is a flat **plinth slab**, not a statue; SAM correctly refused to make it an object, and I dropped it. Plinths/slabs are treated as background.
  - Text prompts ("statue", "horse", ...) only detect statues at 0.05-0.19 confidence on this top-down underwater view and nothing at default gates, so tracking uses point-prompted objects with the detector-confirmation gates relaxed (`score_threshold_detection`, `new_det_thresh`, `masklet_confirmation_enable`, `hotstart_delay` set on the predictor instance; no code edits).
- **Which statues were fitted.** The reference did not bronze every statue (right horse 7 and the top-right pieces 8 stay grey-blue; 2 and 11 are weak). A single RGB->RGB function cannot map both outcomes, so the statue transform is fitted on objects whose graded colour ended up warm/neutral (b* > -8) and changed clearly more than the background: **[3, 4, 5, 6, 9, 10, 12, 13]**. The LUT is applied to all 12 statues.
- **Fit.** Masked-normalised Gaussian blur (sigma 8 px at 1060 px width, so the other region never leaks in), 3 px boundary exclusion, Huber IRLS (delta 0.03), polynomial degree picked by 4-fold spatial cross-validation (background degree 3, statue degree 3), and, outside the observed colour range, extended by carrying over the colour shift of the nearest observed colours (k=8, inverse-distance) rather than extrapolating the fit (an earlier affine fallback blew unseen colours out to white/cyan and was replaced; checked on red, skin, fin, green, blue, magenta, white and grey test colours), light 3-D smoothing, 33^3 `.cube` in encoded BT.709 full-range RGB.
- **Median dE2000 vs REF_GRADED** after applying each LUT with `ffmpeg lut3d interp=tetrahedral` to frame 148 (boundary-excluded):

| region | identity (no grade) | with LUT, blurred | with LUT, raw pixels |
|---|---|---|---|
| statues used in the fit | 14.9 (raw 15.5) | **3.52** | **4.92** |
| all 12 statues | 13.5 | 3.81 | 4.98 |
| background (water, sand, plinths) | 1.96 (raw 2.23) | **1.25** | **1.56** |

The remaining statue error (dE ~4-5) is texture and highlights that Gemini generated; a colour-only LUT cannot reproduce those. Check image: `reference_check_orig_lutgraded_target.jpg` (original | LUT result | target).

| obj | name | in fit | dE2000 raw | dE2000 blurred |
|---|---|---|---|---|
| 2 | small_piece | no | 6.9 | 6.6 |
| 3 | chariot_front | yes | 3.9 | 2.4 |
| 4 | upper_horse | yes | 5.7 | 4.9 |
| 5 | left_horse | yes | 4.8 | 3.4 |
| 6 | center_right_horse | yes | 6.3 | 5.1 |
| 7 | right_horse | no | 5.4 | 4.4 |
| 8 | top_right_pieces | no | 4.2 | 4.6 |
| 9 | center_horse | yes | 6.2 | 4.1 |
| 10 | bottom_left_horse | yes | 4.8 | 3.6 |
| 11 | bottom_left_bits | no | 5.6 | 4.9 |
| 12 | plank | yes | 3.2 | 2.0 |
| 13 | carriage | yes | 4.1 | 2.6 |

Caveat: the statue LUT tints pure white slightly salmon (1,1,1 -> 1,0.75,0.70), which is what bronze highlights do in the reference, but a diver's white gear inside a statue mask would be tinted too.

## Not done (needs your decision)
Step 2 (tracking + flags + correction), Step 3 (full-res mask refinement), Step 4 (grade/composite/encode), Step 5 (verification), contact sheet, and `graded_video_1080p.mp4`. Flagged-frame counts, unresolved ranges: **not available**. Nothing here is estimated or faked.

## Options
1. **Run the full job as specified on this CPU** (about 3.2-3.7 h, chunked and resumable; I would need to be re-invoked to keep it going).
2. **GPU machine** (NVIDIA): upstream SAM 3.1 runs unpatched there and should take minutes. Mac: upstream has no MPS path; the CPU port on Apple silicon is untested, so I can't promise a speed-up.
3. **Fewer statues** (~2.2 s per object per frame): the 6 largest would take ~1.6-1.9 h, but smaller statues would get the background grade.
4. **Shorter section**, e.g. 100 frames around keyframe 148 (~55 min).
5. **SAM keyframes + optical-flow bridging** (SAM every ~6th frame, Farneback in between): ~30-40 min, but it departs from "propagate with the SAM video predictor" and needs your sign-off.
6. "Lower resolution" does **not** help: compute is fixed by the internal 1008x1008 resize.
Also decide the output frame: 1232x1078 is not 16:9 (options: native-aspect 1080p-high file, or pillarbox to 1920x1080; I will not stretch).

## Housekeeping
- A stray log file `/bench2.log` (a few hundred bytes) was created at the filesystem root by an unset shell variable; the safety check blocked my attempt to delete it. Please remove it if you care.
- Working data (frames, caches, checkpoints) live in the session scratchpad; the SAM checkpoint is untouched.
