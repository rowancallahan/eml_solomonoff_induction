# usage: rand_drive2.sh CELL INDEX OUTDIR  -- rand_like.py under the rand-bench budget (300 s wall, 4.5 GB); an overrun writes a failed row
o=$3/$1_$2.jsonl; [ -s $o ] && exit 0
( ulimit -v 4500000; timeout ${CAP:-300} python rand_like.py $1 $2 > $o.tmp 2> $o.err ); c=$?
[ $c -eq 0 ] || echo "{\"cell\": \"$1\", \"index\": $2, \"status\": \"exit$c\", \"strict\": false, \"rule_strict\": false}" > $o.tmp
mv $o.tmp $o
