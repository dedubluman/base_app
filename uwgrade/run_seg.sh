#!/bin/bash
# Sequential SAM 3.1 keyframe segmentation of the three semantic layers.
cd "$(dirname "$0")/.." && source .venv/bin/activate && export PYTHONPATH=$PWD
V=inputs/dive.mov
python uwgrade/seg_sam31.py --input $V --prompt rock  --name rock  --stride 6  --det-thresh 0.3
python uwgrade/seg_sam31.py --input $V --prompt fish  --name fish  --stride 4  --det-thresh 0.15
python uwgrade/seg_sam31.py --input $V --prompt grass --name grass --stride 12 --det-thresh 0.3
echo ALL_SEG_DONE
