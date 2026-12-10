#!/bin/bash
cd /home/user/base_app
while pgrep -f "track2.py fwd" >/dev/null; do sleep 20; done
.venv/bin/python col/track2.py bwd > col/track2_bwd.out 2>&1
.venv/bin/python col/refine2.py > col/refine2.out 2>&1
.venv/bin/python col/qa.py col/masks2_refined col/qa_new.json far_shaft far_plate block far_frag slab bowl > col/qa_new.out 2>&1
echo CHAIN_DONE > col/chain.done
