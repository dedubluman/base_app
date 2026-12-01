#!/bin/bash
# Re-detect rock in ranges where the tracker lost the stones: short chunks => fresh text detection every 4 keyframes.
cd "$(dirname "$0")/.." && source .venv/bin/activate && export PYTHONPATH=$PWD
V=inputs/dive.mov
R="--input $V --prompt rock --name rock --stride 6 --det-thresh 0.3 --chunk 4 --overlap 0 --max-objects 20 --redo"
python uwgrade/seg_sam31.py $R --start 54 --end 156 || exit 1
python uwgrade/seg_sam31.py $R --start 372 --end 474 || exit 1
python uwgrade/seg_sam31.py $R --start 180 --end 222 || exit 1
echo FIX_DONE
