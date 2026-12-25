#!/bin/bash
# bash family_host.sh HOST        One host of the sealed family test (notes/family_run.md), in a checkout of the host's OWN branch.  Sets up what is missing, then runs every shard the list gives to HOST and pushes each one.
# The work runs detached, under a lock; this command only watches it.  So a stop of the command (2-hour limit) stops nothing: give the same command again and it watches on, or starts the work again if it is gone (finished fits are kept).
# Shows shard, set, method, status, seconds, memory.  Nobody opens rows before the auditor grades.
set -euo pipefail; ME=$(realpath "$0"); export HOST=${1:?name of the host in the list} NL=${NL:-/tmp/final3} LIST=${LIST:-notes/family_shards.tsv}; cd "$(git rev-parse --show-toplevel)"; B=$(git branch --show-current); LOG=$NL/work.log
case $B in ""|final-v3|grid-*) echo "not on the host's own branch"; exit 1;; synthesis) [ "$HOST" = synthesis ];; esac; mkdir -p "$NL"
free() { flock -n "$NL/lock" true; }  # the work and everything it started hold the lock
work() {
  exec 9> "$NL/lock"; flock -n 9; echo "WORK STARTS $(date -u +%H:%M)"; if pgrep -af "(_drive|_lin|near_run)\.py run"; then echo "something else runs on this host"; exit 1; fi
  for r in synthesis grid-linear grid-audit; do git config --get-all remote.origin.fetch | grep -q "heads/\($r\|\*\):" || git config --add remote.origin.fetch "+refs/heads/$r:refs/remotes/origin/$r"; done
  if [ "$(git rev-parse --is-shallow-repository)" = true ]; then git fetch -q --unshallow origin synthesis; fi; git fetch -q origin synthesis; git fetch -q origin grid-linear; git fetch -q origin grid-audit
  L=$(git show "origin/synthesis:$LIST"); set -- $(sed -n 's/^# driver //p' <<< "$L"); export COMMIT=$1; set -- $(sed -n 's/^# blocks //p' <<< "$L"); [ $# = 2 ]; git cat-file -e "$1^{commit}"  # "# driver COMMIT", "# blocks COMMIT DIR" (grid-audit)
  S=$NL/src; [ -e "$S" ] || git worktree add -q --detach "$S" "$COMMIT"; [ "$(git -C "$S" rev-parse HEAD)" = "$(git rev-parse "$COMMIT^{commit}")" ]
  if [ ! -e "$NL/setup_ok" ]; then bash "$S/new_law_env/setup.sh"; [ -e "$NL/wt/lin" ] || git worktree add -q --detach "$NL/wt/lin" bcefe73; bash "$NL/wt/lin/lin_env.sh"; "$NL/py/bin/python" "$S/family_drive.py" setup; touch "$NL/setup_ok"; fi
  D=$NL/blocks_$1; if [ ! -e "$D" ]; then rm -rf "$D.tmp"; mkdir -p "$D.tmp"; git archive "$1" "$2" | tar x -C "$D.tmp"; mv "$D.tmp/$2" "$D"; fi
  export LIN="$NL/py/bin/python $NL/wt/lin/family_lin.py"; echo "SHARDS START $(date -u +%H:%M)"; exec bash "$S/family_shard.sh" "$HOST" "$D"
}
if [ "${2:-}" = work ]; then work; exit; fi
touch "$LOG"; if free; then N=$(wc -l < "$LOG"); setsid nohup bash "$ME" "$HOST" work >> "$LOG" 2>&1 < /dev/null & sleep 5; else N=$(($(wc -l < "$LOG") - 5)); echo "still at work"; fi
tail -n +$((N > 0 ? N + 1 : 1)) -f "$LOG" & T=$!; trap 'kill $T' EXIT; while ! free; do sleep 5; done; sleep 2
tail -n 1 "$LOG" | grep -q "^ALL SHARDS DONE" || { echo "THE WORK STOPPED WITHOUT BEING DONE: give the same command again; if it stops twice at the same place, report the last 30 lines of $LOG"; exit 1; }
