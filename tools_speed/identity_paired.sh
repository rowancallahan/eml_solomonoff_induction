# usage: paired.sh OUT "SETS" DIR1 DIR2 DIR3 DIR4 : each set with the four code versions side by side (same contention), sets one after another
S=/tmp/claude-0/s/497454863627/scratchpad; O=$1; SETS=$2; shift 2; cd /tmp/claude-0/s/497454863627/scratchpad/gm
for i in $SETS; do L=$(sed -n ${i}p /tmp/claude-0/s/497454863627/scratchpad/idsets.tsv); K=$(sed -n ${i}p /tmp/claude-0/s/497454863627/scratchpad/idsteps.txt)
  for d in "$@"; do mkdir -p $O/$(basename $d); python /tmp/claude-0/s/497454863627/scratchpad/identity.py $d "$L" $K > $O/$(basename $d)/$i.json 2> $O/$(basename $d)/$i.err & done; wait
done; echo paired done
