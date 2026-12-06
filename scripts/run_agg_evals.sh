#!/bin/bash
cd /home/user/computational_reasoning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for u in "1 BIND" "1 SHUF" "2 BIND" "2 SHUF" "3 BIND" "3 SHUF" "4 BIND" "4 SHUF" "5 BIND" "5 SHUF"; do echo "$u"; done | xargs -P 4 -L 1 sh -c '[ -f runs/e4_agg/s$0_$1.json ] || python -m scripts.e4_aggregate eval $0 $1' >> runs/logs/agg_evals.log 2>&1
echo AGG_ALL_DONE >> runs/logs/agg_evals.log
