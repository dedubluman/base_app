#!/usr/bin/env bash
# pass 4, stages 2-5 after the restoration has finished: test-1 metric, re-warp, MC denoise + deband, RIFE re-run (identical timeline), sharpness equalisation, meta check
cd /home/user/base_app/work && . venv/bin/activate
while kill -0 848 2>/dev/null; do sleep 15; done          # 848 = the restoration python process
echo "restored windows: $(ls frames_R/*.png | wc -l)" > chain4a.log
python ../dive_grade/restore_src.py measure > qa4_test1.log 2>&1;                                              echo "measure rc=$?" >> chain4a.log
python ../dive_grade/warp_restored.py > warp2.log 2>&1 && python ../dive_grade/warp_restored.py check >> warp2.log 2>&1; echo "warp rc=$?" >> chain4a.log
python ../dive_grade/denoise_mc2.py > denoise4.log 2>&1;                                                       echo "denoise rc=$?" >> chain4a.log
RIFE_SRC=frames_D2 RIFE_DST=frames_I2 RIFE_META=interp_meta2.json python ../dive_grade/interp_rife.py run > rife4.log 2>&1; echo "rife rc=$?" >> chain4a.log
RIFE_DST=frames_I2 RIFE_META=interp_meta2.json python ../dive_grade/equalize.py > eq4.log 2>&1;               echo "equalize rc=$?" >> chain4a.log
python - >> chain4a.log <<'PY'
import json; a=json.load(open('interp_meta.json')); b=json.load(open('interp_meta2.json')); print('INTERP META IDENTICAL (timestamps/speed ramp):', a==b, len(a), len(b))
PY
echo CHAIN4A_DONE >> chain4a.log
