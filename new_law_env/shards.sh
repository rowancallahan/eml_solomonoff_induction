#!/bin/bash
# Runs shards one after the other and pushes each as "unread":  shards.sh HOST REPO BLOCK.npz N K1 K2 ..      REPO = your checkout, on your own branch.  The same line resumes after a stop; finished shards are skipped.
# Shows law, method, status, seconds, memory only.  Nobody opens rows or equations before all 1,800 rows are graded.
set -euo pipefail
HOST=$1; REPO=$2; BLOCK=$(realpath "$3"); N=$4; shift 4; export HOST; S=/tmp/newlaw_drv; cd "$REPO"
[ -e $S ] || git worktree add -q --detach $S 37ad88a6344c0a0c11a7bac494eed18b6d049bbd
[ "$(sha256sum $S/new_law_drive.py | cut -c1-16)" = ad0d5b1f945c16ab ]
for k in "$@"; do f=results/newlaw_$(basename "$BLOCK" .npz)_$(printf %02d "$k").jsonl
  [ -e "$REPO/$f" ] && { echo "shard $k is there"; continue; }
  /tmp/newlaw/py/bin/python $S/new_law_drive.py run "$BLOCK" "$k/$N" "/tmp/newlaw/$(basename "$f")"
  mkdir -p results; cp "/tmp/newlaw/$(basename "$f")"* results/; git add "$f"*; git commit -qm "unread: new-law shard $k/$N, host $HOST" -- "$f"*
  for t in 5 15 45 120; do git push -q origin HEAD && break; sleep $t; done; [ "$(git rev-parse HEAD)" = "$(git ls-remote origin "$(git branch --show-current)" | cut -f1)" ]
  echo "PUSHED shard $k $(git rev-parse --short HEAD) $(date -u +%H:%M)"
done; echo ALL SHARDS DONE
