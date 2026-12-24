#!/bin/bash
# HOST=name bash diag/start_run.sh main|vasst|dry N K [K ..]      in a checkout of the host's own branch that holds the frozen commit of search-additive; parts K of N.  Sets the host up (venv, three versions by hash, data by hash), runs the parts, pushes each one to the branch checked out.
# The same command resumes: finished parts are skipped, a started one goes on.  A part that drifts twice is pushed as .drift files and left.  Nobody opens rows before the grading.
set -euo pipefail; shopt -s nullglob; cd "$(dirname "${BASH_SOURCE[0]}")/.."; export HOST=${HOST:?} NL=${NL:-/tmp/start_fix}; W=$1 N=$2; shift 2; B=$(git branch --show-current); [ -n "$B" ] && [ "$B" != search-additive ]; mkdir -p "$NL"
exec 9> "$NL/lock"; flock -n 9 || { echo "a run, or the driver left over from a killed one, still works here; wait, or stop it (pkill -9 -f _drive.py) and give the same command again"; exit 4; }
git fetch -q origin grid-audit synthesis; for c in a331ec8e55416e81169177b7ee5ca248ddc38194 b3ada3167ea2cc996b2cea248d161fef34eec10d; do git cat-file -e "$c^{commit}" 2> /dev/null || git fetch -q --depth 1 origin "$c"; done
[ -e "$NL/py/ok" ] || { rm -rf "$NL/py"; python3 -m venv "$NL/py"; "$NL/py/bin/pip" install -q numpy==2.5.3 scipy==1.18.1 sympy==1.14.0 scikit-learn==1.10.0; touch "$NL/py/ok"; }
RES=${RES:-results/start_fix}; mkdir -p "$RES"; D="$NL/py/bin/python ${DRIVER:-diag/start_drive.py}"; $D setup
drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
for K in "$@"; do n=${W}_$K.jsonl; O=$NL/$n; R=$RES/$n; if [ -e "$R" ] || [ "$(drifts "$R")" -ge 2 ]; then echo "SKIP $K"; continue; fi
  echo "START $W $K/$N $(date -u +%H:%M)"
  if [ ! -e "$O" ]; then setsid $D run "$W" "$K/$N" "$O" & p=$!; trap 'kill -KILL -- -$p 2> /dev/null || true' EXIT
    while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ]; then kill -KILL -- -$p || true; fi; sleep 2; done; wait $p || [ "$(drifts "$O")" -ge 2 ]; trap - EXIT; fi
  cp "$O"* $RES/ 2> /dev/null || cp "$O".drift.* $RES/; rm -f $RES/*.part; [ ! -e "$R" ] || $D check "$R" "$W" "$K/$N"
  git add "$RES"; git commit -qm "unread: ${RES#results/} $W $K/$N, host $HOST" -- "$RES"
  for t in 5 15 45 120 0; do git push -q -u origin HEAD && break; [ $t != 0 ]; sleep $t; done; [ -e "$R" ] && w="PUSHED complete" || w="GIVEN UP, drifted twice, only .drift files pushed, needs another host:"; echo "$w $W $K $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done; echo "ALL PARTS DONE"
