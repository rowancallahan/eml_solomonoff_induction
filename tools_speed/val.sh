# usage: val.sh GEN A B -> $S/res/val_GEN/  ; final code, 300 s and 4.5 GB per draw, no lasso; resumable
S=/tmp/claude-0/s/497454863627/scratchpad; cd $S/w_final; cp $S/bench_rand_val.py bench_rand.py; mkdir -p $S/res/val_$1; export RAND_VAL=1
seq $2 $(($3-1)) | xargs -P 4 -I{} sh -c "[ -s $S/res/val_$1/{}.jsonl ] || { ( ulimit -v 4500000; timeout 300 python $S/rand_lite.py $1 {} > $S/res/val_$1/{}.tmp 2> $S/res/val_$1/{}.err ); c=\$?; [ \$c -eq 0 ] || python $S/rand_lite.py $1 {} stub \$c > $S/res/val_$1/{}.tmp 2>> $S/res/val_$1/{}.err; mv $S/res/val_$1/{}.tmp $S/res/val_$1/{}.jsonl; }"
cat $S/res/val_$1/*.jsonl > $S/res/val_$1.jsonl
