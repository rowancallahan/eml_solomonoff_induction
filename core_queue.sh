#!/bin/bash
# step 1 of core_poly.py: every method on the first block (108 datasets); needs BMS_DIR
set -e
for m in oracle median ols2 lasso2 gbm; do HOST_FACTOR=1 python core_poly.py run $m; done
python core_poly.py run v2
NPROC=2 python core_poly.py run lasso3; NPROC=2 python core_poly.py run ols3
for m in pysr bms sissopp; do python core_poly.py run $m; done
NPROC=2 python core_poly.py run tabpfn
