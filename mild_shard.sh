#!/bin/bash
# bash mild_shard.sh HOST K N   from a worktree of mild-symbolic, on a host set up by synthesis new_law_env/setup.sh (NL, default /tmp/newlaw).  Development data: rows may be opened.
set -euo pipefail; export HOST=$1 NL=${NL:-/tmp/newlaw}
exec "$NL/py/bin/python" mild_drive.py run data_mild/standin.npz "$2/$3" "$NL/mild_standin_$2.jsonl"
