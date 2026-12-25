#!/bin/bash
# Runs shards one after the other and pushes each as "unread":  shards.sh HOST REPO BLOCK.npz N K1 K2 ..      REPO = your checkout, on your own branch.  The same line resumes after a stop; finished and moved shards are skipped.
# Setup elsewhere than /tmp/newlaw: put NL=dir in front.
# The first run of a shard whose host factor stays within 20% counts.  A shard that drifts twice here is stopped and reported as MOVED: another host runs it, all five methods.  Every .drift file is pushed.
# Shows law, method, status, seconds, memory only.  Nobody opens rows or equations before all 1,800 rows are graded.
set -euo pipefail; shopt -s nullglob
HOST=$1; REPO=$2; BLOCK=$(realpath "$3"); N=$4; shift 4; export HOST; export NL=${NL:-/tmp/newlaw}; S=$NL/drv; T=$NL; [ -e "$T/julia_ok" ]; DRIVE=${DRIVE:-"$T/py/bin/python $S/new_law_drive.py"}; cd "$REPO"
[ -e $S ] || git worktree add -q --detach $S 37ad88a6344c0a0c11a7bac494eed18b6d049bbd
[ "$(sha256sum $S/new_law_drive.py | cut -c1-16)" = ad0d5b1f945c16ab ]
drifts() { local a=("$T/$b".drift.*); echo ${#a[@]}; }
for k in "$@"; do b=newlaw_$(basename "$BLOCK" .npz)_$(printf %02d "$k").jsonl; f=results/$b
  if [ -e "$f" ] || [ "$(drifts)" -ge 2 ] && [ -z "$(git status --porcelain -- results)" ]; then echo "shard $k is finished or moved"; continue; fi
  if [ ! -e "$T/$b" ] && [ "$(drifts)" -lt 2 ]; then
    setsid $DRIVE run "$BLOCK" "$k/$N" "$T/$b" & p=$!
    while kill -0 $p 2>/dev/null; do [ "$(drifts)" -ge 2 ] && { kill -KILL -- -$p; break; }; sleep 1; done
    wait $p || [ "$(drifts)" -ge 2 ]  # any other failure stops here
  fi
  mkdir -p results; cp "$T/$b"* results/; [ -e "$f" ] && w="unread: new-law shard $k/$N, host $HOST" || w="unread: new-law shard $k/$N drifted twice on host $HOST, moves"
  git add results/"$b"*; git commit -qm "$w" -- results/"$b"*
  for t in 5 15 45 120; do git push -q origin HEAD && break; sleep $t; done; [ "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$(git branch --show-current)" | cut -f1)" ]
  [ -e "$f" ] && echo "PUSHED shard $k $(git rev-parse --short HEAD) $(date -u +%H:%M)" || echo "MOVED shard $k: drifted twice"
done; echo ALL SHARDS DONE
