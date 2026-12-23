#!/bin/bash
# COMMIT=<frozen commit of grid-audit> bash sine_run.sh HOST     in a checkout of the host's own branch.  Sets the host up, then runs every shard that notes/sine_shards.tsv on origin/grid-audit gives to HOST and pushes each one to the branch checked out.
# The list ("BLOCK K/N HOST PART"; PART pair = base and candidate, needs no Julia; pysr = PySR alone, only on hosts with new_law_env/setup.sh done) and the data are read from origin/grid-audit before each shard; only the run of the host named there counts.  Without work it looks every minute, until the list has the line END.  The same command resumes.  A shard that drifts twice is pushed as .drift files and left.  Nobody opens rows before the grading.
set -euo pipefail; shopt -s nullglob; export HOST=$1; export NL=${NL:-/tmp/newlaw}; mkdir -p "$NL"
git fetch -q origin grid-audit synthesis; C=$(git rev-parse "${COMMIT:?}")
[ -e "$NL/drv" ] || git worktree add -q --detach "$NL/drv" 18589aa; [ -e "$NL/aud_${C:0:8}" ] || git worktree add -q --detach "$NL/aud_${C:0:8}" "$C"; W=$NL/aud_${C:0:8}; [ "$(git -C "$W" rev-parse HEAD)" = "$C" ]
for c in a331ec8e55416e81169177b7ee5ca248ddc38194 656966a3dd016d9c3fb3ea99d4289abbabe91eae b3ada3167ea2cc996b2cea248d161fef34eec10d; do git cat-file -e "$c^{commit}" 2> /dev/null || git fetch -q --depth 1 origin "$c"; done
[ "$(python3 -c "import sys; print(sys.version.split()[0])")" = 3.13.18 ]; [ -x "$NL/py/bin/python" ] || { python3 -m venv "$NL/py"; "$NL/py/bin/pip" install -q --no-deps -r "$NL/drv/new_law_env/requirements.txt"; }
P="$NL/py/bin/python $W/audit/sine_drive.py"; PART=pair $P setup
drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
while :; do git fetch -q origin grid-audit; next=
  while read -r B K H PART; do n=sine_${B}_${PART}_${K%/*}.jsonl; if [ "$H" = "$HOST" ] && [ ! -e "results/$n" ] && [ "$(drifts "results/$n")" -lt 2 ]; then next=1; break; fi; done < <(git show origin/grid-audit:notes/sine_shards.tsv | grep -v "^#\|^END")
  if [ -z "$next" ]; then if git show origin/grid-audit:notes/sine_shards.tsv | grep -q "^END"; then echo "ALL SHARDS OF $HOST DONE"; exit; fi; sleep 60; continue; fi
  [ -e "$NL/$B.npz" ] || { git show "origin/grid-audit:data_new_laws/${B}_sha256.json" > "$NL/${B}_sha256.json"; git show "origin/grid-audit:data_new_laws/$B.npz" > "$NL/$B.tmp"; [ "$(sha256sum < "$NL/$B.tmp" | cut -c1-64)" = "$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["file"])' "$NL/${B}_sha256.json")" ]; mv "$NL/$B.tmp" "$NL/$B.npz"; }
  O=$NL/$n; echo "START $B $PART $K $(date -u +%H:%M)"; mkdir -p results
  if [ ! -e "$O" ] && [ "$(drifts "$O")" -lt 2 ]; then PART=$PART setsid $P run "$NL/$B.npz" "$K" "$O" & p=$!
    while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ] && [ ! -e "$O" ]; then kill -KILL -- -$p; fi; sleep 1; done; wait $p || [ "$(drifts "$O")" -ge 2 ]; fi
  for f in "$O" "$O".drift.*; do [ ! -e "$f" ] || cp "$f" results/; done; git add results/"$n"*; git commit -qm "unread: $B $PART $K, host $HOST" -- results/"$n"*
  for t in 5 15 45 120 0; do git push -q -u origin HEAD && break; [ $t != 0 ]; sleep $t; done; echo "PUSHED $B $PART $K $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done
