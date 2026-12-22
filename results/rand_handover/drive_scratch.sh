# usage: drive.sh GEN SEED OUTDIR  -- one draw, 300 s wall and 4.5 GB address space; on failure a stub row (status timeout / oom-or-crash)
cd /home/user/eml_solomonoff_induction; o=$3/$1_$2.jsonl; [ -e $o ] && exit 0
( ulimit -v 4500000; timeout 300 python bench_rand.py $1 $2 $(($2+1)) > $o 2> $o.err ); c=$?
[ $c -eq 0 ] || python bench_rand.py stub $1 $2 $([ $c -eq 124 ] && echo timeout || echo "exit$c") > $o 2>> $o.err
