#!/bin/bash
# The whole GPU part of the pilot (notes/gpu_pilot.md): set-up, check, arm 2, arm 1; the rows and logs end in one file, OUT/gpu_pilot_results.tar.gz, also when a step fails or the time is over.
#   on any machine with this repository:  bash diag/gpu_job.sh pack gpu_pilot.tar.gz        everything the GPU machine needs, so it needs no access to GitHub
#   on the GPU machine:                   tar xzf gpu_pilot.tar.gz && HOURS=8 bash gpu_pilot/diag/gpu_job.sh run OUT        the same command resumes
# HOURS: limit for all of it (default 8; arms 1 and 2 need 6.7).  AFTER: a command for the very end, e.g. "sudo shutdown -h now".  TORCH: another torch for pip.  DEVICE=cpu SECONDS_=20 ONLY=2 ARGS1="--batch 100 --steps 100 --depth 3" ARGS2="--batch 4000": a rehearsal.
set -euo pipefail; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CODE_COMMIT=a331ec8e55416e81169177b7ee5ca248ddc38194; PATCH_COMMIT=2795a7fcd269936bbe9733b8308b634af5335a28; DATA_COMMIT=ec2ff0f4da6cc746961d879b99ab74b4f97e9a20
if [ "$1" = pack ]; then T=$(mktemp -d); P=$T/gpu_pilot; mkdir -p "$P/diag" "$P/code" "$P/gaudit/data_new_laws"; cd "$HERE"; git diff --quiet HEAD -- diag; git fetch -q origin synthesis grid-audit
  git archive $CODE_COMMIT | tar x -C "$P/code" --wildcards '*.py' --exclude='*/*'; git show $PATCH_COMMIT:notes/main_next.patch > "$T/p"; (cd "$P/code"; git init -q .; git apply --include='infer.py' --include='model.py' --include='bench_unified.py' "$T/p"; rm -rf .git)
  git show $DATA_COMMIT:data_new_laws/block.npz > "$P/gaudit/data_new_laws/block.npz"; cp diag/gpu_pilot.py diag/gpu_pilot_dev.json diag/gpu_traps.py diag/gpu_job.sh "$P/diag/"; git rev-parse HEAD > "$P/COMMIT"; (cd "$P"; find . -type f ! -name SHA256 -exec sha256sum {} + | sort -k2 > SHA256); cd - > /dev/null; tar czf "$2" -C "$T" gpu_pilot; rm -rf "$T"; ls -la "$2"; exit; fi
[ "$1" = run ]; mkdir -p "$2"; OUT=$(cd "$2" && pwd); HOURS=${HOURS:-8}; END=$(python3 -c "import time; print(int(time.time() + 3600 * $HOURS))"); DEVICE=${DEVICE:-cuda}; cd "$HERE"; sha256sum --quiet -c SHA256
exec 9> "$OUT/lock"; flock -n 9 || { echo "a job (or a fit left over from one) still runs in $OUT: pgrep -af gpu_pilot.py"; exit 4; }
trap 'c=$?; echo "$(date -u +%FT%TZ) END, exit code $c" >> "$OUT/job.log"; tar czf "$OUT/gpu_pilot_results.tar.gz" -C "$OUT" $(cd "$OUT"; ls | grep -E "\.(jsonl|log)$"); echo "RESULTS: $OUT/gpu_pilot_results.tar.gz (exit code $c)"; ${AFTER:-true}' EXIT
exec > >(tee -a "$OUT/job.log") 2>&1; echo "$(date -u +%FT%TZ) START $(cat COMMIT), $HOURS hours at most"
if [ "$DEVICE" = cuda ]; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "$V" -ge 580 ] || [ -n "${TORCH:-}" ] || { echo "driver $V: the default torch (CUDA 13.2) needs 580 or newer.  Take a machine with a newer driver, or set TORCH='torch==2.14.* --index-url https://download.pytorch.org/whl/cu126'"; exit 3; }; fi
PY=${PYTHON:-python3}
[ -e venv/ok ] || { rm -rf venv; if $PY -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then $PY -m venv venv; else $PY -m pip install -q --user uv; $PY -m uv venv -q --seed --python 3.13 venv; fi  # numpy 2.5 needs Python 3.12; many rented machines have 3.10
  venv/bin/pip install -q numpy==2.5.3 scipy==1.18.1 sympy==1.14.0; venv/bin/pip install -q ${TORCH:-torch==2.16.0}; touch venv/ok; }
export CODE=$HERE/code GAUDIT=$HERE/gaudit PYTHONUNBUFFERED=1; P="venv/bin/python diag/gpu_pilot.py"; left() { echo $((END - $(date +%s))); }
timeout "$(left)" $P check --device "$DEVICE"
for k in 2 1; do A=ARGS$k; echo "$(date -u +%FT%TZ) arm $k"; timeout "$(left)" $P run --arm $k --device "$DEVICE" --seconds "${SECONDS_:-600}" --only "${ONLY:-99}" ${!A:-} --out "$OUT/arm$k.jsonl"; done; echo "ALL ARMS DONE"
