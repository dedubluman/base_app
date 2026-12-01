# starart: starfish + artifact grade (SAM 3.1)

```
source .venv/bin/activate                      # py3.12, CPU torch, pip install -e sam3/
python starart_masks.py    --input inputs/player_export.mov   # SAM 3.1 tracking (resumable, ~1.5 h on 4 CPU cores)
python starart_validate.py --input inputs/player_export.mov --every 25   # independent detector drift check
python starart_stabilize.py --input inputs/player_export.mov  # flow-assisted repair + diagnostics (out/diag/)
python starart_fit.py                                         # fit grade from ungraded frame 202 + reference still
python starart_render.py   --input inputs/player_export.mov --output output/player_export_graded_1080p.mp4
python starart_verify.py   --input inputs/player_export.mov --output output/player_export_graded_1080p.mp4
```
Notes: starfish seed = text prompt on frame 298; artifact seed = clicks on frame 200 (text prompts find nothing);
chunk re-seeding uses k-means clicks (6 clicks lost the lobe/cylinder at seams). `--layout portrait` renders 1080x1920.
