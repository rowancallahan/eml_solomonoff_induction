#!/bin/bash
# usage: ./par.sh SUITE [names...]  -> results/unified_SUITE.jsonl (4 shards in parallel)
S=$1; shift; mkdir -p /tmp/sh_$S
for k in 0 1 2 3; do SHARD=$k/4 python bench_unified.py $S "$@" > /tmp/sh_$S/$k.jsonl 2> /tmp/sh_$S/$k.err & done; wait
cat /tmp/sh_$S/?.jsonl > results/unified_$S$OUTSUF.jsonl; wc -l results/unified_$S$OUTSUF.jsonl; tail -n3 /tmp/sh_$S/?.err
