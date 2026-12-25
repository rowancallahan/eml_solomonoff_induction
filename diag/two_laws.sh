#!/bin/bash
# Diagnosis after the grading (notes/time_repair.md): laws 870915 and 871066 again, main_next2 (next) and repaired (rep) in turn, one fit at a time.   NL=.. PY=.. bash diag/two_laws.sh OUT FACTOR
cd "$(dirname "${BASH_SOURCE[0]}")/.."; B=$(python3 -c "print(110.4*$2)")
one() { echo "{\"seed\": $1, \"method\": \"$2\", \"run\": \"$3\", \"row\": $($PY diag/start_drive.py one $2 time1800 $1 $4 | grep '^ROW ' | cut -c5-)}" >> "$1.tmp"; cat "$1.tmp" >> "$OUT"; rm "$1.tmp"; }
OUT=$1; set -e
for i in 1 2 3; do for s in 870915 871066; do for m in $([ $((i % 2)) = 1 ] && echo next rep || echo rep next); do one $s $m $i $B; done; done; done
for s in 870915 871066; do for m in next rep; do one $s $m nolimit 1e7; done; done
