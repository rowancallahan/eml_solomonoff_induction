# usage: srb54.sh CODE_DIR TAG CAP [BUDGET] -> $S/res/TAG.jsonl  (the 54 SRBench problems of notes/srbench.md, noise 0, 4 parallel, resumable)
S=/tmp/claude-0/s/497454863627/scratchpad; mkdir -p $S/res/$2; export SRB=$S/srb
cd $SRB && python -c "import srbench as S; print('\n'.join(S.SUBSET))" | xargs -P 4 -I{} sh -c "[ -s $S/res/$2/{}.jsonl ] || { python $S/speed_bench.py one $1 {} $3 $4 > $S/res/$2/{}.tmp 2> $S/res/$2/{}.err; mv $S/res/$2/{}.tmp $S/res/$2/{}.jsonl; }"
cat $S/res/$2/*.jsonl > $S/res/$2.jsonl; python $S/speed_bench.py tab $S/res/$2.jsonl | tail -1
