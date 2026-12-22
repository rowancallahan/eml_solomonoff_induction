# usage: idrun.sh CODE_DIR OUT_DIR STEPSFILE|pilot:SECONDS   (4 at a time; STEPSFILE: line i = steps of set i)
S=/tmp/claude-0/s/497454863627/scratchpad; cd /tmp/claude-0/s/497454863627/scratchpad/gm; mkdir -p $2
seq 1 67 | xargs -P 4 -I{} sh -c 'L=$(sed -n {}p /tmp/claude-0/s/497454863627/scratchpad/idsets.tsv); K=$3; [ -f "$3" ] && K=$(sed -n {}p $3); python /tmp/claude-0/s/497454863627/scratchpad/identity.py $1 "$L" $K > $2/{}.json 2> $2/{}.err' sh $1 $2 $3
echo idrun done
