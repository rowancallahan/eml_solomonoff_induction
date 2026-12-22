#!/bin/bash
# Step 2 and the fresh test (arms unit and root) of notes/core_poly.md: four frozen arms on the same core_poly sets.  usage (repository root, clean clone with all branches fetched):
#   bash step2_arms.sh setup DIR            -> DIR/{ref,unit,syn,syng,bg}: ref = reference code for the host factor only
#   bash step2_arms.sh run DIR FIRST LAST   -> DIR/out/s2_{unit,syn,syng,bg}.jsonl, all arms of a seed next to each other, 4 fits in parallel, resumable
#   ARMS="unit syn" (default: all four): the arms to run
set -e; D=$(realpath -m "$2"); C=e2aff9e
if [ "$1" = setup ]; then
  mkdir -p $D/out; for a in ref:ab65582 unit:$C syn:f258d6a syng:f258d6a bg:76d2703 new:fbcde1e P:fbcde1e F:fbcde1e E:fbcde1e root:6aac3e1; do git worktree add -q --detach $D/${a%%:*} ${a##*:}; done
  for a in ref syn syng bg new P F E root; do git show $C:core_poly.py > $D/$a/core_poly.py; done
  git show $C:notes/core_group_on_f258d6a.patch > $D/g.patch; (cd $D/syng && git apply $D/g.patch)
  for a in P F E; do (cd $D/$a && git apply $OLDPWD/notes/core_${a}_on_fbcde1e.patch); done
  (cd $D/root && git apply $OLDPWD/notes/core_root_fix_on_6aac3e1.patch)
  (cd $D && sha256sum {unit,syn,syng,bg,new}/{graph_eml,core_poly,bench_unified}.py syn{,g}/{model,infer}.py {new,P,F,E,root}/{model,infer}.py bg/linear.py)
else
  export PYTHONDONTWRITEBYTECODE=1 NPROC=1 GROUP= HOST_FACTOR=${HOST_FACTOR:-$(cd $D/ref && python -c "import core_poly as C; print(round(C.factor(),3))")}; echo host factor $HOST_FACTOR; cd $D
  for s in $(seq $3 $4); do for a in ${ARMS:-unit syn syng bg}; do echo $a $s; done; done | xargs -P 4 -L 1 sh -c 'cd $0 && python core_poly.py run v2 $1 1 ../out/s2_$0.jsonl 2>> ../out/err'
fi
