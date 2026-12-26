#!/bin/bash
# Side group of the family test (family_side.py) on one host, in a checkout of the host's OWN branch at the frozen commit:   bash family_side.sh HOST TAG_qq [TAG_qq ..]
# Sets up what is missing (NL, default /tmp/final3, may be that of the main run), then runs each file and pushes its rows, results/family_side_TAG_qq.jsonl.  One at a time per host, and not beside the main run.  The same command resumes.  Shows set, method, status, seconds, memory only.
# "PUSHED" = the file is complete.  "MOVED" = the host's speed drifted twice, only .drift files: another host must run it.
set -euo pipefail; shopt -s nullglob; export HOST=${1:?} NL=${NL:-/tmp/final3}; shift; cd "$(dirname "${BASH_SOURCE[0]}")"; export SRC=$NL/side_src; SYN=8fb433ad AUD=${AUD:-fc15f5da} DIR=${DIR:-data_family_test}
case $(git branch --show-current) in ""|synthesis|grid-audit) echo "not on the host's own branch"; exit 1;; search-additive) [ "$HOST" = search-additive ] || { echo "only the host search-additive runs on this branch"; exit 1; };; esac
mkdir -p "$NL" results; exec 9> "$NL/lock"; flock -n 9 || { echo "a run still works on this host: wait, then give the same command again"; exit 1; }; if pgrep -af "(_drive|_lin|near_run|family_side)\.py run"; then echo "something else runs on this host"; exit 1; fi
if [ "$(git rev-parse --is-shallow-repository)" = true ]; then git fetch -q --unshallow origin; fi; git fetch -q origin synthesis; git fetch -q origin grid-audit
[ -e "$SRC" ] || { git worktree add -q --detach "$SRC.tmp" "$SYN"; git worktree move "$SRC.tmp" "$SRC"; }; [ -e "$NL/side_ok" ] || { bash "$SRC/new_law_env/setup.sh"; touch "$NL/side_ok"; }
D=$NL/side_blocks_$AUD; [ -e "$D" ] || { rm -rf "$D.tmp"; mkdir "$D.tmp"; git archive "$AUD" "$DIR" | tar x -C "$D.tmp"; mv "$D.tmp/$DIR" "$D"; }
drifts() { local a=("$1".drift.*); echo ${#a[@]}; }
for B in "$@"; do n=family_side_$B.jsonl; O=$NL/$n; if [ -e "results/$n" ]; then echo "DONE BEFORE $B"; continue; fi; echo "START $B $(date -u +%H:%M)"
  if [ ! -e "$O" ] && [ "$(drifts "$O")" -lt 2 ]; then setsid "$NL/py/bin/python" "$PWD/family_side.py" run "$D/$B.npz" "$O" & p=$!; trap 'kill -KILL -- -$p 2> /dev/null || true' EXIT
    while kill -0 $p 2> /dev/null; do if [ "$(drifts "$O")" -ge 2 ] && [ ! -e "$O" ]; then kill -KILL -- -$p || true; fi; sleep 1; done; wait $p || [ "$(drifts "$O")" -ge 2 ]; trap - EXIT; fi
  for f in "$O" "$O".drift.*; do [ ! -e "$f" ] || cp "$f" results/; done; [ -e "results/$n" ] && w=PUSHED || w=MOVED; git add results/family_side_"$B"*; git commit -qm "unread: family side group $B, host $HOST, $w" -- results/family_side_"$B"*
  for t in 5 15 45 120 0; do git push -q -u origin HEAD && break; [ $t != 0 ]; sleep $t; done; echo "$w $B $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done; echo "ALL FILES DONE"
