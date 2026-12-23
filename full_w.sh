#!/bin/bash
# Full runs of w = 1/2 against the present prior, both arms on the same host, set by set in turn.  From a checkout of mild-symbolic on a fresh host:   bash full_w.sh HOST K N BLOCKS      (BLOCKS: near,laws,dev | final)
# prior_w.patch = prior_knobs.patch without the two proposal lines that matter only for g; g stays N here.  Shards and marks: notes/full_w.md.  CAND=1: on the search candidate 2afce91 instead of a331ec8; CAND=2: on a331ec8 + notes/combined.patch of search-additive be9cfad8.  The code is checked by hash.  Needs python 3.13 and pip only; about 1 minute to set up; resumes with the same command.  Ends with DONE.
set -euo pipefail; H=$1 K=$2 N=$3 B=$4 R=$PWD C=${CAND:-0} W=${W:-/tmp/full_w${CAND:+_c$CAND}}; mkdir -p "$W"
[ "$(python3 -c 'import sys; print(sys.version.split()[0])')" = 3.13.18 ]; [ -x "$W/py/bin/python" ] || python3 -m venv "$W/py"
"$W/py/bin/pip" install -q numpy==2.5.3 scipy==1.18.1 sympy==1.14.0 pandas==3.0.5
git fetch -q origin grid-audit synthesis search-additive
[ -e "$W/ga" ] || git worktree add -q --detach "$W/ga" "${GAC:-dfc6e20}"; [ -e "$W/syn" ] || git worktree add -q --detach "$W/syn" ad07a8f
if [ ! -e "$W/code" ]; then git worktree add -q --detach "$W/code" a331ec8
  [ "$C" != 1 ] || git show 2afce91:notes/round2.patch | git -C "$W/code" apply
  [ "$C" != 2 ] || git show be9cfad8:notes/combined.patch | git -C "$W/code" apply
  git -C "$W/code" apply "$R/notes/patches/prior_w.patch"; fi
SUM=(fb463969a46f7dd7 5a3b4de3841098a8 5e8678d607530715); [ "$(cat "$W/code/infer.py" "$W/code/model.py" | sha256sum | cut -c1-16)" = "${SUM[$C]}" ]
export HOST=$H GA=$W/ga SYN=$W/syn NP=${NP:-3} BUDGET=200; O=$W/full_${B//,/_}${CAND:+_c$CAND}_${K}of$N.jsonl
"$W/py/bin/python" opt_run.py "$W/code" "$O" "$K/$N" "$B" now=0,0,1,1 half=0,.5,1,1
mkdir -p results; cp "$O" results/; echo "DONE: results/$(basename "$O"), $(wc -l < "$O") rows"
