#!/bin/bash
# The 64 added real sets on a fresh host. usage: bash real_more_run.sh K HOST   (K = 0, 1 or 2 of three hosts; about 5 h). Resumable: run the same line again.
# Needs only python 3.13 with pip, 4 cores and the open hosts pypi.org, conda.anaconda.org, data.openml.org, www.openml.org, github.com (Julia packages), the TabPFN weights host its package falls back to when huggingface.co is refused (weights checked by sha256).
set -euo pipefail; cd "$(dirname "$0")"; T=$PWD/data/real_sets/raw/tools; mkdir -p $T; K=$1; export HOST=more-$2 MORE=1 WT=$T/wt SPLITS="f0 f1 f2 f3 f4" MAMBA_ROOT_PREFIX=$T/mm JULIA_PKG_SERVER="" TABPFN_DISABLE_TELEMETRY=1
pip install -q -r env/requirements.txt; pip install -q torch==2.16.0 tabpfn==10.5.0
M=micromamba-2.10.0-1.tar.bz2; [ -f $T/$M ] || curl -sSf -o $T/$M https://conda.anaconda.org/conda-forge/linux-64/$M; echo "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad  $T/$M" | sha256sum -c --quiet; tar -xjf $T/$M -C $T bin/micromamba
for e in su boom; do [ -d $T/mm/envs/$e ] || $T/bin/micromamba create -y -q -n $e -f env/r_$e.lock; done; [ -d $T/mm/envs/jl ] || $T/bin/micromamba create -y -q -n jl -f env/julia.lock; export PYTHON_JULIAPKG_EXE=$T/mm/envs/jl/bin/julia; export RSCRIPT_susier=$T/mm/envs/su/bin/Rscript RSCRIPT_boom=$T/mm/envs/boom/bin/Rscript
git cat-file -e b3ada31^{commit} 2>/dev/null || git fetch -q origin b3ada3167ea2cc996b2cea248d161fef34eec10d; git cat-file -e a331ec8^{commit} 2>/dev/null || git fetch -q origin a331ec8e55416e81169177b7ee5ca248ddc38194
[ -d $WT/v2 ] || git worktree add --detach $WT/v2 b3ada3167ea2cc996b2cea248d161fef34eec10d; git diff --quiet a331ec8 -- model.py infer.py icept.py bench_unified.py graph_eml.py
python -W ignore real_more_data.py fetch $K/3                                            # every file and every cleaned matrix against its sha256
for m in lasso ridge linear gbm susier boom ours operon pysr tabpfn; do python -W ignore real_new.py one sim:200:8 f0 $m 20 > $T/smoke_$m.log 2>&1 && grep -q "^ROW" $T/smoke_$m.log && echo "smoke $m ok" || { tail -5 $T/smoke_$m.log; exit 1; }; done
(cd ~/.cache/tabpfn; sha256sum -c --quiet -) < env/tabpfn.sha256; python -c "import juliapkg, tomllib; assert tomllib.load(open(juliapkg.project() + '/Manifest.toml', 'rb'))['deps']['SymbolicRegression'][0]['version'] == '2.7.2'"
[ "${SETUP_ONLY:-}" ] && { echo SETUP OK; exit 0; }
python -W ignore real_new.py run "lasso ridge linear gbm susier boom ours operon pysr" $K/3
CAP=7200 python -W ignore real_new.py run tabpfn $K/3
echo "DONE: commit results/real_new/$HOST.jsonl"
