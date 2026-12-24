#!/bin/bash
# Fresh block for the printed shares; rule: notes/shares_block.md.  In a checkout of real-data on an idle host of log_half.sh:   A=<commit of grid-audit>; git show $A:audit/shares_run.sh > /tmp/shares_run.sh; A=$A bash /tmp/shares_run.sh HOST LOG K 2      LOG = 0 | 1, K = 0 | 1: 150 fits each
# Code = a331ec8 + main_next.patch (2795a7f) + dense6.patch, pinned by hash.  Nobody opens rows before all 600 are in.  The same line resumes.  Two fits side by side (up to 4.7 GB each, 15 GB hosts).  DRY=1: set up, check every hash, measure the host factor, stop before any fit.
set -euo pipefail; export HOST=$1 LOG=$2 NPROC=2; K=$3; N=$4; R=$PWD; W=${W:-/tmp/shares_mn}; [ "$N" = 2 ] && [[ $LOG$K = [01][01] ]]; mkdir -p "$W/family" results/shares; unset THETA
D6=5bc2dc2d5d9904997110b599a3b24013165a4d90; SUM=186b7737a616e6ad
[ "$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.13 ]; [ -x "$W/py/bin/python" ] || python3 -m venv "$W/py"; export PATH=$W/py/bin:$PATH
pip install -q numpy==2.5.3 scipy==1.18.1 scikit-learn==1.10.0 sympy==1.14.0 pandas==3.0.5
git fetch -q origin a331ec8e55416e81169177b7ee5ca248ddc38194 b3ada3167ea2cc996b2cea248d161fef34eec10d synthesis grid-audit real-data
[ -e "$W/v2" ] || git worktree add -q --detach "$W/v2" b3ada3167ea2cc996b2cea248d161fef34eec10d
if [ ! -e "$W/code" ]; then git worktree add -q --detach "$W/code" a331ec8e55416e81169177b7ee5ca248ddc38194; git show 2795a7fcd269936bbe9733b8308b634af5335a28:notes/main_next.patch | git -C "$W/code" apply -; git show "$D6:patches/dense6.patch" | git -C "$W/code" apply -; fi
[ "$(cat "$W"/code/{infer,model,bench_unified}.py | sha256sum | cut -c1-16)" = "$SUM" ]
for f in family family_dense shares_fit; do git show "$A:audit/$f.py" > "$W/family/$f.py"; done; [ "$(cat "$W"/family/{family,family_dense}.py | sha256sum | cut -c1-16)" = 0a6539901c34274e ]
export WT=$W FAMILY_DIR=$W/family; O=$R/results/shares/log${LOG}_$K.jsonl; F=$(python -c 'import real_cv as C; from multiprocessing.pool import ThreadPool; print(round(C.cal(ThreadPool(4)), 3))'); echo "host factor $F"; [ -z "${DRY:-}" ] || { echo "DRY OK"; exit; }
(cd "$W/code"; python -W ignore "$W/family/shares_fit.py" "$O" "$K/2" "$F"); [ "$(wc -l < "$O")" = 150 ]; git add "$O"; git commit -qm "unread: shares block, log $LOG, $K/2, host $HOST"; for t in 5 15 45 120 0; do git push -q origin HEAD && break; [ $t != 0 ]; sleep $t; done; echo "PUSHED $(git rev-parse --short HEAD)"
