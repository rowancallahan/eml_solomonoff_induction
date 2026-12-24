#!/bin/bash
# Shares of the "many small effects" line for w = 1/2, log scale: y -> exp(y), 300 development sets, half K (0 or 1) of 2. Rule: notes/together.md. From a checkout of real-data on an idle fresh host, python 3.13 and pip only:
#   bash patches/log_half.sh HOST K 2      -> results/together/log-half-HOST-K.jsonl, 150 rows; three side by side (up to 4.7 GB each); a killed worker stops it; resumes with the same line. TRY=1: one set only.
# Code, checked by hash: a331ec8 + synthesis' main_next.patch (2795a7fc, blob a3a784c7) + patches/dense5.patch, default w.
set -euo pipefail; cd "$(dirname "$0")/.."; R=$PWD H=$1 K=$2 N=$3 W=${W:-/tmp/log_half}; [ "$N" = 2 ]; [ "$K" = 0 ] || [ "$K" = 1 ]; mkdir -p "$W/family" results/together
[ "$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.13 ]; [ -x "$W/py/bin/python" ] || python3 -m venv "$W/py"; export PATH=$W/py/bin:$PATH
pip install -q numpy==2.5.3 scipy==1.18.1 scikit-learn==1.10.0 sympy==1.14.0 pandas==3.0.5
git fetch -q origin a331ec8e55416e81169177b7ee5ca248ddc38194 b3ada3167ea2cc996b2cea248d161fef34eec10d synthesis grid-audit
[ -e "$W/v2" ] || git worktree add -q --detach "$W/v2" b3ada3167ea2cc996b2cea248d161fef34eec10d
if [ ! -e "$W/code" ]; then git worktree add -q --detach "$W/code" a331ec8e55416e81169177b7ee5ca248ddc38194
  git show 2795a7fcd269936bbe9733b8308b634af5335a28:notes/main_next.patch | git -C "$W/code" apply -; git -C "$W/code" apply "$R/patches/dense5.patch"; fi
for f in family family_dense; do git show ce08aff18192e529900535e3a028f086fa43fb00:audit/$f.py > "$W/family/$f.py"; done
(cd "$W/code"; sha256sum -c --quiet "$R/patches/dense5.sha256"; cd "$W/family"; sha256sum -c --quiet "$R/patches/dense3_family.sha256")
export WT=$W FAMILY_DIR=$W/family LOG=1 NPROC=3; unset THETA; O=$R/results/together/log-half-$H-$K.jsonl
F=$(python -c 'import real_cv as C; from multiprocessing.pool import ThreadPool; print(round(C.cal(ThreadPool(4)), 3))'); echo "host factor $F"
(cd "$W/code"; python -W ignore "$R/patches/dense_exp.py" "$O" "$K/2" "$F"); n=$(wc -l < "$O"); [ "${TRY:-}" ] || [ "$n" = 150 ]; echo "DONE: $O, $n rows"
