#!/bin/bash
# Full runs of w = 1/2 against the present prior, both arms on the same host, set by set in turn.  From a checkout of mild-symbolic on a fresh host:   bash full_w.sh HOST K N BLOCKS      (BLOCKS: near,laws,dev | final)
# prior_w.patch = prior_knobs.patch without the two proposal lines that matter only for g; g stays N here.  Shards and marks: notes/full_w.md.  CAND=1: on the search candidate 2afce91 instead of a331ec8.  Needs python 3.13 and pip only; about 1 minute to set up; resumes with the same command.  Ends with DONE.
set -euo pipefail; H=$1 K=$2 N=$3 B=$4 R=$PWD W=${W:-/tmp/full_w}; mkdir -p "$W"
[ "$(python3 -c 'import sys; print(sys.version.split()[0])')" = 3.13.18 ]; [ -x "$W/py/bin/python" ] || python3 -m venv "$W/py"
"$W/py/bin/pip" install -q numpy==2.5.3 scipy==1.18.1 sympy==1.14.0 pandas==3.0.5
git fetch -q origin grid-audit synthesis search-additive
[ -e "$W/ga" ] || git worktree add -q --detach "$W/ga" "${GAC:-dfc6e20}"; [ -e "$W/syn" ] || git worktree add -q --detach "$W/syn" ad07a8f
if [ ! -e "$W/code" ]; then git worktree add -q --detach "$W/code" a331ec8; [ -z "${CAND:-}" ] || git show 2afce91:notes/round2.patch | git -C "$W/code" apply; git -C "$W/code" apply "$R/notes/patches/prior_w.patch"; fi
export HOST=$H GA=$W/ga SYN=$W/syn NP=${NP:-3} BUDGET=200; O=$W/full_${B//,/_}_${K}of$N.jsonl
"$W/py/bin/python" opt_run.py "$W/code" "$O" "$K/$N" "$B" now=0,0,1,1 half=0,.5,1,1
mkdir -p results; cp "$O" results/; echo "DONE: results/$(basename "$O"), $(wc -l < "$O") rows"
