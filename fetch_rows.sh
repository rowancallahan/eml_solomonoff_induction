#!/bin/bash
# bash fetch_rows.sh DIR : the rival rows that count, one host per shard (notes/mild_symbolic.md); shards not pushed yet are named
set -euo pipefail; mkdir -p "$1"
for q in noise:gap_0 grid-pysr-b:rest_0 grid-pysr-b:gap_1 grid-pysr-b:rest_1 grid-pysr-a:gap_2 srbench:rest_2 grid-v2-wide:gap_3 grid-v2-wide:rest_3 grid-v2-wide:rest_5 grid-pysr-b:rest_4 grid-pysr-a:rest_12 synthesis:rest_6 synthesis:rest_7; do
  b=${q%%:*}; f=${q##*:}; git fetch -q origin "$b"
  if [ -n "$(git ls-tree --name-only "origin/$b" "results/mild_$f.jsonl")" ]; then git show "origin/$b:results/mild_$f.jsonl" > "$1/$f.jsonl"; else echo "missing: $f ($b)"; fi
done
