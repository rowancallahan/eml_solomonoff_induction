#!/bin/bash
# usage: ./par.sh SUITE [names...]  -> results/v2_SUITE.jsonl (4 shards in parallel)
S=$1; shift; D=${TMPDIR:-/tmp}/sh_$S; mkdir -p $D
for k in 0 1 2 3; do SHARD=$k/4 python bench_unified.py $S "$@" > $D/$k.jsonl 2> $D/$k.err & done; wait
cat $D/?.jsonl > results/v2_$S.jsonl; wc -l results/v2_$S.jsonl; tail -n3 $D/?.err
