#!/bin/bash
# Calibration of "many small effects" with the candidate, one scale. usage, from a full clone of real-data on an idle host with python 3.13:  bash patches/dense3_run.sh LOG HOST    (LOG = 1: exp(y), 0: y as drawn)  -> results/dense3/logLOG-HOST.jsonl. 300 sets, about 3 h; resumable with the same line.
set -euo pipefail; cd "$(dirname "$0")/.."; R=$PWD; L=$1; T=$R/data/real_sets/raw/dense3; mkdir -p $T/family results/dense3; export WT=$T/wt FAMILY_DIR=$T/family OUT=$R/results/dense3/log$L-$2.jsonl
pip install -q numpy==2.5.3 scipy==1.18.1 scikit-learn==1.10.0 sympy==1.14.0 pandas==3.0.5
git fetch -q origin a331ec8e55416e81169177b7ee5ca248ddc38194 b3ada3167ea2cc996b2cea248d161fef34eec10d search-additive grid-audit
[ -d $WT/v2 ] || git worktree add -q --detach $WT/v2 b3ada3167ea2cc996b2cea248d161fef34eec10d
[ -d $T/cand ] || { git worktree add -q --detach $T/cand a331ec8e55416e81169177b7ee5ca248ddc38194; git show be9cfad8d80a6de7f1b5dd5c1be81c406d685d81:notes/combined.patch | git -C $T/cand apply -; git -C $T/cand apply $R/patches/dense3.patch; }
for f in family family_dense; do git show ce08aff18192e529900535e3a028f086fa43fb00:audit/$f.py > $T/family/$f.py; done; (cd $T/cand; sha256sum -c --quiet $R/patches/dense3.sha256; cd $T/family; sha256sum -c --quiet $R/patches/dense3_family.sha256)
[ "${SETUP_ONLY:-}" ] && { echo SETUP OK; exit 0; }
fac() { python -c 'import real_cv as C; from multiprocessing.pool import ThreadPool; print(round(C.cal(ThreadPool(4)), 3))'; }; F=$(fac); echo "host factor $F"
(cd $T/cand; LOG=$L python -W ignore $R/patches/dense_exp.py $OUT 0/1 $F); echo "host factor after $(fac)"; echo "DONE $(wc -l < $OUT) rows: commit $OUT"
