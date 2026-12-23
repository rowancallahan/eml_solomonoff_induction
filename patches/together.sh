#!/bin/bash
# The three candidate changes together (a331ec8 + combined.patch be9cfad8 + dense4.patch + prior_w.patch), 300 sets on the normal scale, w = .115 and w = 1/2 in turn, 4 parts, one host factor per part for both arms. usage: CODE=checkout WT=.. FAMILY_DIR=.. bash patches/together.sh
set -euo pipefail; R=$(cd "$(dirname "$0")/.."; pwd); O=$R/results/together; mkdir -p $O; export LOG=0 NPROC=3
fac() { (cd $R; python -c 'import real_cv as C; from multiprocessing.pool import ThreadPool; print(round(C.cal(ThreadPool(4)), 3))'); }
for k in 0 1 2 3; do F=$(fac); echo "part $k factor $F"; for a in half:0,0.5,1,1 now:0,0,1,1; do (cd $CODE; THETA="[${a#*:}]" python -W ignore $R/patches/dense_exp.py $O/${a%%:*}.jsonl $k/4 $F); done; done
echo "factor after $(fac)"; wc -l $O/*.jsonl; [ $(cat $O/half.jsonl $O/now.jsonl | wc -l) = 600 ]; echo TOGETHER DONE
