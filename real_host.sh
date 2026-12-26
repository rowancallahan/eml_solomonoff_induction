#!/bin/bash
# bash real_host.sh HOST        One host of the run on the real sets (notes/real_run.md), in a checkout of the host's OWN branch (same name).  Sets up what is missing, then runs every job that notes/real_shards.tsv on origin/synthesis gives to HOST and pushes each one.
# The list is read again before EACH job: lines "TAG_qq K/N JOB HOST", JOB = sym (real_drive.py), lin (real_lin.py), tab (real_tab.py), side (family_side.py, BMS and SISSO++, only sets with p <= 50).  Without work it looks every minute, until the list has the line END.
# A stop of this command (2-hour limit) stops the work too: GIVE THE SAME COMMAND AGAIN, finished fits are kept.  Set-up only: SETUP_ONLY=1.
# A job that drifts twice is pushed as .drift files and left (MOVED).  Shows set, method, status, seconds, memory; nobody opens rows before the auditor grades.
set -euo pipefail; shopt -s nullglob; ME=$(realpath "$0"); export HOST=${1:?name of the host in the list} NL=${NL:-/tmp/real1} LIST=${LIST:-notes/real_shards.tsv}; cd "$(git rev-parse --show-toplevel)"; LOG=$NL/work.log
[ "$(git branch --show-current)" = "$HOST" ]; mkdir -p "$NL"
free() { flock -n "$NL/lock" true; }  # the work and everything it started hold the lock
list() { git fetch -q origin synthesis; git show "origin/synthesis:$LIST"; }
drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
setup() {
  for r in synthesis grid-linear grid-audit; do git config --get-all remote.origin.fetch | grep -q "heads/\($r\|\*\):" || git config --add remote.origin.fetch "+refs/heads/$r:refs/remotes/origin/$r"; done
  if [ "$(git rev-parse --is-shallow-repository)" = true ]; then git fetch -q --unshallow origin synthesis; fi; for r in grid-linear grid-audit final-v3-fix; do git fetch -q origin $r; done
  L=$(list); COMMIT=$(sed -n 's/^# driver //p' <<< "$L"); S=$NL/src; export SRC=$S LIN=$NL/wt/lin; [ -e "$S" ] || git worktree add -q --detach "$S" "$COMMIT"; [ "$(git -C "$S" rev-parse HEAD)" = "$(git rev-parse "$COMMIT^{commit}")" ]
  if [ ! -e "$NL/setup_ok" ]; then
    bash "$S/new_law_env/setup.sh"; [ -e "$NL/wt/lin" ] || git worktree add -q --detach "$NL/wt/lin" bcefe73; bash "$NL/wt/lin/lin_env.sh"; "$NL/py/bin/python" "$S/real_drive.py" setup
    [ -x "$NL/tab/bin/python" ] || python3 -m venv "$NL/tab"; "$NL/tab/bin/pip" install -q --no-deps -r "$S/real_env/tabpfn.txt"
    TABPFN_DISABLE_TELEMETRY=1 "$NL/tab/bin/python" -c "import numpy as np; from tabpfn import TabPFNRegressor as T; from tabpfn.constants import ModelVersion as V; X = np.random.default_rng(0).normal(size=(60, 3)); T.create_default_for_version(V.V2, device='cpu', random_state=0).fit(X, X[:, 0]).predict(X)"  # fetches the weights
    (cd ~/.cache/tabpfn; sha256sum -c -) < "$S/real_env/tabpfn.sha256"; touch "$NL/setup_ok"; fi
  set -- $(sed -n 's/^# blocks //p' <<< "$L"); [ $# = 2 ]; D=$NL/blocks_$1; if [ ! -e "$D" ]; then rm -rf "$D.tmp"; mkdir -p "$D.tmp"; git archive "$1" "$2" | tar x -C "$D.tmp"; mv "$D.tmp/$2" "$D"; fi
}
work() {
  exec 9> "$NL/lock"; flock -n 9; echo "WORK STARTS $(date -u +%H:%M)"; if pgrep -af "(_drive|_lin|_tab|near_run|family_side)\.py run"; then echo "something else runs on this host"; exit 1; fi; setup; echo "SETUP OK $(date -u +%H:%M)"; [ -z "${SETUP_ONLY:-}" ] || { echo "ALL JOBS DONE (set-up only)"; exit; }
  while :; do L=$(list); next=
    while read -r B K J H; do n=real_${J}_${B}_${K%/*}.jsonl; if [ "$H" = "$HOST" ] && [ ! -e "results/$n" ] && [ "$(drifts "results/$n")" -lt 2 ]; then next=1; break; fi; done < <(grep -v "^#\|^END" <<< "$L")
    if [ -z "$next" ]; then if grep -q "^END" <<< "$L"; then echo "ALL JOBS DONE"; exit; fi; sleep 60; continue; fi
    O=$NL/$n; case $J in sym) X="$NL/py/bin/python $S/real_drive.py";; lin) X="$NL/py/bin/python $S/real_lin.py";; side) X="$NL/py/bin/python $S/family_side.py";; tab) X="$NL/tab/bin/python $S/real_tab.py";; *) exit 1;; esac; echo "START $J $B $K $(date -u +%H:%M)"
    if [ ! -e "$O" ] && [ "$(drifts "$O")" -lt 2 ]; then if [ $J = side ]; then A=("$D/$B.npz" "$O"); [ $K = 0/1 ]; else A=("$D/$B.npz" "$K" "$O"); fi; setsid $X run "${A[@]}" & p=$!
      while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ] && [ ! -e "$O" ]; then kill -KILL -- -$p; pkill -KILL -f "${X##* } one" || true; fi; sleep 1; done
      wait $p || [ "$(drifts "$O")" -ge 2 ]; fi
    mkdir -p results; for f in "$O" "$O".drift.* "${O%.jsonl}"_own*.npz; do [ ! -e "$f" ] || cp "$f" results/; done; git add results/"${n%.jsonl}"*
    [ -e "results/$n" ] && w=PUSHED || w=MOVED; git commit -qm "unread: real sets $J $B $K, host $HOST, $w" -- results/"${n%.jsonl}"*
    for t in 5 15 45 120 0; do git push -q -u origin HEAD && break; [ $t != 0 ]; sleep $t; done; echo "$w $J $B $K $(git rev-parse --short HEAD) $(date -u +%H:%M)"
  done
}
if [ "${2:-}" = work ]; then work; exit; fi
touch "$LOG"; if free; then N=$(wc -l < "$LOG"); setsid nohup bash "$ME" "$HOST" work >> "$LOG" 2>&1 < /dev/null & sleep 5; else N=$(($(wc -l < "$LOG") - 5)); echo "still at work"; fi
tail -n +$((N > 0 ? N + 1 : 1)) -f "$LOG" & T=$!; trap 'kill $T' EXIT; while ! free; do sleep 5; done; sleep 2
tail -n 1 "$LOG" | grep -q "^ALL JOBS DONE" || { echo "THE WORK STOPPED WITHOUT BEING DONE: give the same command again; if it stops twice at the same place, report the last 30 lines of $LOG"; exit 1; }
