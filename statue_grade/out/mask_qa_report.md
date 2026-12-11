# mask_qa_report

**Status: all steps run; `graded_video_1080p.mp4` delivered, with the known problems listed below. Step 0's time gate was passed on your instruction (full CPU run).**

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

### Projection (the full run was then approved)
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

## Step 2 - tracking (done, with caveats)
- Chunks (the 300-frame chunks did not fit in 15 GiB; first try of 90-frame chunks was OOM-killed at frame 76 of a chunk, so chunks were reduced to 46 frames and **each chunk runs in its own process**, 8 chunks, 12 statue objects, one object id per statue for the whole clip, no re-ids). Total tracking time 3.1 h:

| chunk | frames | time |
|---|---|---|
| C0 | 104-193 | 46 min |
| F1 | 186-231 | 24 min |
| F2 | 224-269 | 21 min |
| F3 | 262-307 | 21 min |
| F4 | 300-323 | 10 min |
| B1 | 66-111 | 24 min |
| B2 | 24-69 | 24 min |
| B3 | 0-31 | 18 min |

- Chunks after the keyframe chunk C0 (keyframe 148, both directions) are seeded on the overlap frame (8 frames) with point prompts derived from the previous chunk's masks (the multiplex model does not support `add_mask`); in the overlap the earlier chunk's mask is kept.
- **Two defects found and fixed along the way (both mine):** (1) the first attempt wrote empty masks, because upstream's partial-propagation path only refines cached detector output and discards the tracker's own masks for point-prompted objects; I wrapped `_build_sam2_output` in my own process (`samlib.enable_tracker_only`, upstream files untouched) and re-ran. (2) The Step 0 benchmark counted object ids, not mask areas, but the tracker did run, so its timings stand.
- No scene cut found in the clip (SSIM-to-frame-148 evolves continuously), so no re-prompt for cuts.

## Step 2.5/2.6 - flags and correction
Flag thresholds as specified (IoU<0.85, area change>10%, centroid>1.5% width, Farneback-warp IoU<0.80). The "moving non-statue object" test is only a **proxy**: mask pixels whose motion differs from the global seabed (homography) motion. I could not detect fish/divers with a separate model; no fish or diver was visible in the contact-sheet frames.
- Raw tracking: **72 flagged frames, 237 flag events** (114 object-frame events: **71 explained by the object touching the frame edge** while the camera moves, objects 8 and 10 mostly; **43 remain, in 20 runs / 30 frames**).
- Correction pass 1 (re-seed flagged objects from the clean preceding frame, re-propagate the run): 77 frames / 272 events (worse; the jump moved one frame later).
- Correction pass 2 (bidirectional: also propagate back from the next clean frame, crossfade by position): 75 frames / 258 events (no real gain). I stopped there rather than run a third identical-in-kind pass; **the delivered video uses the original, uncorrected tracking masks** because they scored best.
- **Unresolved runs (frames):** 1-4, 10, 24-25, 31-32, 66, 104, 106-108, 112-113, 150, 167, 170, 194, 200, 203, 206-207, 232, 270, 308, 314-315, 318. Several sit at chunk seams (104-113, 194, 232, 270, 308) and involve small/ambiguous objects 2, 11, 13, 9.
- Union-of-statues check on the masks (same thresholds): raw 10 flagged frames -> **5 after Step 3 refinement** (24, 104, 194, 232, 308).

## Step 3 - mask refinement
Per frame: union of object labels, 3x3 opening, components <150 px removed, guided filter (source frame as guide, radius 4 px, cv2.ximgproc), +-2 frame smoothing **of the mask only**, compensated by Farneback flow so the camera motion does not smear edges (weights 1-2-3-2-1), 1 px Gaussian feather, no erosion/dilation. SAM's API only returns binary masks at video resolution (no soft logits), so the soft edge comes from the guided filter. No contact-shadow handling. Final masks stay as 8-bit PNGs in the session scratchpad; the FFV1 mask video was an intermediate (`mask.mkv`) used for the merge.

## Step 4 - render
Lossless 16-bit RGB FFV1 intermediates (`graded_bg`, `graded_statue`; BT.709 tv->full conversion, `lut3d interp=tetrahedral`), `maskedmerge` (base = background grade, overlay = statue grade, mask = refined mask), then scale to 1234x1080 (native aspect 1232x1078 is not 16:9, **not stretched**; pillarbox to 1920x1080 on request), H.264 CRF 18 preset slow, yuv420p, tagged BT.709 tv, AAC audio stream copied. The same two locked LUTs are used for every frame (no auto white balance/exposure).

## Step 5 - verification (output)
`graded_video_1080p.mp4`: h264 1234x1080 yuv420p, BT.709 (range tv, transfer bt709, primaries bt709), 324 frames, 29.97 fps (30000/1001), 10.81 s, AAC stereo 44.1 kHz copied (10.82 s), **11,984,248 bytes (11.4 MiB)**, 8.9 Mb/s. Frame count equals the source's 324. Contact sheet of 6 frames (first, middle, last, two flagged, one moving-object-proxy frame): `contact_sheet.jpg`.

## Defect-fix pass (after delivery)
SAM lost three statues that are static on the seabed when they crossed the frame edge or went into shadow. Fix: take a well-segmented SAM mask from a reference frame and warp it forward/backward with chained SIFT+RANSAC homographies (ROI-restricted). It replaces SAM only where SAM had collapsed; everything else keeps the SAM mask. Contours checked visually on 6 frames per object.
- **Object 13 (carriage):** frames 193-323 from reference frame 170 (SAM collapsed to the dark hollow).
- **Object 10 (bottom-left horse):** frames 193-323 from reference 160 and frames 0-28 from reference 40 (SAM covered only the head/a fragment; area now 36k-91k px, continuous).
- **Object 9 (centre statue):** frames 193-235 from reference 170 (SAM covered only the head and upper body).
- Re-refined (Step 3), re-rendered (Step 4). Union-mask area: largest frame-to-frame change 10.1% (frame 103, a SAM object entering the frame), none elsewhere above 8%.

## Known problems
- Warped masks inherit the reference mask's outline: object 9's tail tip is included in 193-235 and not afterwards (small step at frame 236, softened by the 5-frame mask smoothing). Objects 9/10/13 warps accumulate small error over 100+ frames (parallax of the 3D relief); edges can be a few px off.
- Object 11 is empty after frame ~180 and some small statue fragments are in no mask, so they stay background-graded. Plinth slabs are intentionally background.
- The grade is a colour-only LUT: bronze/olive tone, but not the generated surface detail of the Gemini reference. The statue LUT slightly tints whites.
- Mask-to-statue lock was checked on 6 frames visually plus metrics; I did not review all 324. The earlier unresolved flag runs (e.g. 104-114, 308-318) were not re-triaged.

## Housekeeping
- A stray log file `/bench2.log` (a few hundred bytes) was created at the filesystem root by an unset shell variable; the safety check blocked my attempt to delete it. Please remove it if you care.
- Working data (frames, caches, checkpoints) live in the session scratchpad; the SAM checkpoint is untouched.
