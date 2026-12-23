#!/bin/bash
# bash family_shard.sh HOST BLOCKDIR    in a checkout of your own branch, on a host set up by new_law_env/setup.sh.  Runs every shard that notes/family_shards.tsv on origin/synthesis gives to HOST, and pushes each one.
# The list is read again before EACH shard, so a change needs no message: lines "TAG_qq K/N JOB HOST", JOB = sym (family_drive.py) or lin (LIN="$NL/py/bin/python $NL/wt/lin/family_lin.py", grid-linear bcefe73; its models are the _own*.npz files); the run of the host named there counts, no other.  Without work it looks every minute, until the list has the line END.  The same command resumes.
# A shard that drifts twice is pushed as .drift files and left (MOVED): the coordinator gives it to another host.  Status, time and memory only; nobody opens rows before the grading.
set -euo pipefail; shopt -s nullglob; export HOST=$1; D=$(realpath "$2"); export NL=${NL:-/tmp/newlaw}; R=$(pwd); LIST=${LIST:-notes/family_shards.tsv}
C=$(git rev-parse "${COMMIT:?commit of the driver}"); W=$NL/fam; [ -e "$W" ] || git worktree add -q --detach "$W" "$C"; [ "$(git -C "$W" rev-parse HEAD)" = "$C" ]
drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
while :; do git fetch -q origin synthesis; L=$(git show "origin/synthesis:$LIST"); next=
  while read -r B S J H; do n=family_${J}_${B}_${S%/*}.jsonl; if [ "$H" = "$HOST" ] && [ ! -e "results/$n" ] && [ "$(drifts "results/$n")" -lt 2 ]; then next=1; break; fi; done < <(grep -v "^#\|^END" <<< "$L")
  if [ -z "$next" ]; then if grep -q "^END" <<< "$L"; then echo "ALL SHARDS DONE"; exit; fi; sleep 60; continue; fi
  O=$NL/$n; case $J in sym) X="$NL/py/bin/python $W/family_drive.py";; lin) X=${LIN:?};; esac; echo "START $J $B $S $(date -u +%H:%M)"
  if [ ! -e "$O" ] && [ "$(drifts "$O")" -lt 2 ]; then setsid $X run "$D/$B.npz" "$S" "$O" & p=$!
    while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ] && [ ! -e "$O" ]; then kill -KILL -- -$p; pkill -KILL -f "${X##* }" || true; fi; sleep 1; done
    wait $p || [ "$(drifts "$O")" -ge 2 ]; fi
  mkdir -p results; F=("$O" "$O".drift.* "${O%.jsonl}"_own*.npz); for f in "${F[@]}"; do [ ! -e "$f" ] || cp "$f" results/; done; git add results/"${n%.jsonl}"*
  [ -e "results/$n" ] && w=PUSHED || w=MOVED; git commit -qm "unread: family shard $J $B $S, host $HOST, $w" -- results/"${n%.jsonl}"*
  for t in 5 15 45 120 0; do git push -q origin HEAD && break; [ $t != 0 ]; sleep $t; done; echo "$w $J $B $S $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done
