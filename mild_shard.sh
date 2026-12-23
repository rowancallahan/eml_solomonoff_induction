#!/bin/bash
# bash mild_shard.sh HOST BLOCK K N   from a worktree of mild-symbolic, on a host set up by synthesis new_law_env/setup.sh (NL, default /tmp/newlaw).  Development data: rows may be opened.  METHODS="pysr operon .." picks the arms.
set -euo pipefail; export HOST=$1 NL=${NL:-/tmp/newlaw}; P=$NL/py/bin/python
"$P" gap_block.py "$2" check
exec "$P" mild_drive.py run "data_mild/$2.npz" "$3/$4" "$NL/mild_$2_$3.jsonl"
