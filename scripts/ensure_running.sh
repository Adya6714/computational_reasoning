#!/bin/bash
# Idempotent: (re)launch any unfinished E4 deterministic worker and the pooled E2A if not already running. Safe to run repeatedly.
cd /home/user/computational_reasoning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_XET=1
i=0
for w in "2:BIND,4:BIND" "2:SHUF,4:SHUF" "3:BIND,5:BIND" "3:SHUF,5:SHUF"; do
  i=$((i+1))
  pgrep -f "e4_det_unit 70m $w" >/dev/null || nohup python -m scripts.e4_det_unit 70m "$w" >> runs/logs/e4det_w$i.log 2>&1 &
done
if [ ! -f runs/cache/e2a_pooled/DONE ]; then pgrep -f run_e2a_pooled >/dev/null || nohup python -m scripts.run_e2a_pooled >> runs/logs/e2a_pooled2.log 2>&1 & fi
sleep 2; date -u; pgrep -af "e4_det_unit|run_e2a_pooled" | cut -c1-90
