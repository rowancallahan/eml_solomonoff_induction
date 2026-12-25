#!/bin/bash
# HOST=name bash seeds/seeds_run.sh seeds|dry K [K ..]     parts K of 0..9 (notes/seeds.md), in a checkout of the host's own branch that holds the frozen commit of synthesis.
# Sets the host up, runs the parts, pushes each to the branch checked out.  The same command resumes.  A part that drifts twice is pushed as .drift files and left.  Nobody opens rows before all 10 parts are in.
set -euo pipefail; shopt -s nullglob; cd "$(dirname "${BASH_SOURCE[0]}")/.."; export HOST=${HOST:?} NL=${NL:-/tmp/seeds}; W=$1; shift; N=10; [ "$W" = seeds ] || { N=1; }
B=$(git branch --show-current); [ -n "$B" ] && [ "$B" != synthesis ]; mkdir -p "$NL"; export SA=$NL/sa RES=results/seeds; FROZEN=060382d8
exec 9> "$NL/lock"; flock -n 9 || { echo "a run still works here; wait, or stop it (pkill -9 -f seeds_drive.py) and give the same command again"; exit 4; }
git fetch -q origin search-additive grid-audit synthesis; for c in a331ec8e55416e81169177b7ee5ca248ddc38194 b3ada3167ea2cc996b2cea248d161fef34eec10d; do git cat-file -e "$c^{commit}" 2> /dev/null || git fetch -q --depth 1 origin "$c"; done
[ -e "$SA" ] || git worktree add -q --detach "$SA" $FROZEN; [ "$(git -C "$SA" rev-parse --short=8 HEAD)" = $FROZEN ] && [ -z "$(git -C "$SA" status --porcelain)" ]
[ -e "$NL/py/ok" ] || { rm -rf "$NL/py"; python3 -m venv "$NL/py"; "$NL/py/bin/pip" install -q numpy==2.5.3 scipy==1.18.1 sympy==1.14.0 scikit-learn==1.10.0; touch "$NL/py/ok"; }
export PYTHONDONTWRITEBYTECODE=1; D="$NL/py/bin/python seeds/seeds_drive.py"; $D setup; mkdir -p $RES; drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
for K in "$@"; do n=${W}_$K.jsonl; O=$NL/$n; R=$RES/$n; if [ -e "$R" ] || [ "$(drifts "$R")" -ge 2 ]; then echo "SKIP $K"; continue; fi
  echo "START $W $K/$N $(date -u +%H:%M)"
  if [ ! -e "$O" ]; then setsid $D run "$W" "$K/$N" "$O" & p=$!; trap 'kill -KILL -- -$p 2> /dev/null || true' EXIT
    while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ]; then kill -KILL -- -$p || true; fi; sleep 2; done; wait $p || [ "$(drifts "$O")" -ge 2 ]; trap - EXIT; fi
  [ "$W" = seeds ] || { $D check "$O" "$W" "$K/$N"; echo "DRY RUN OK, nothing pushed"; continue; }
  for f in "$O" "$O".drift.*; do [ ! -e "$f" ] || cp "$f" $RES/; done; [ ! -e "$R" ] || $D check "$R" "$W" "$K/$N"
  git add $RES; git commit -qm "unread: seeds $K/$N, host $HOST" -- $RES
  for t in 5 15 45 120 0; do git push -q -u origin HEAD && break; [ $t != 0 ]; sleep $t; done; [ -e "$R" ] && w="PUSHED complete" || w="GIVEN UP, drifted twice, needs another host:"; echo "$w $K $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done; echo "ALL PARTS DONE"
