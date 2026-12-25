#!/bin/bash
# One command per host, from the repository checkout (branch synthesis): bash new_law_env/setup.sh      Everything goes to $NL (default /tmp/newlaw); ends with "SETUP OK" or stops at the first error.
set -euo pipefail
NL=${NL:-/tmp/newlaw}; E=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$E"); mkdir -p "$NL"; cd "$NL"; export JULIA_PKG_SERVER="" JULIA_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1
[ "$(python3 -c 'import sys; print(sys.version.split()[0])')" = 3.13.18 ]
[ -x py/bin/python ] || python3 -m venv py
py/bin/pip install -q --no-deps -r "$E/requirements.txt"
if [ ! -e julia ]; then  # Julia 1.13.5: one that juliapkg installed on this host before, else a download that can resume
  for b in $(find / -xdev -path "*/pyjuliapkg/install/bin/julia" 2>/dev/null); do [ "$("$b" --startup-file=no -e 'print(VERSION)')" = 1.13.5 ] && ln -sfn "$(dirname "$(dirname "$b")")" julia; done
  [ -e julia ] || { curl -sSfL -C - --retry 30 --retry-all-errors --speed-limit 50000 --speed-time 30 -o julia.tgz https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-1.13.5-linux-x86_64.tar.gz; echo "3e43b510e4174d2cf711d181eeb6980f87116224eac9d8c9a0ec21d6ec8acad1  julia.tgz" | sha256sum -c; tar xzf julia.tgz; ln -sfn julia-1.13.5 julia; }
fi
export PYTHON_JULIAPKG_EXE=$NL/julia/bin/julia
if [ ! -e julia_ok ]; then mkdir -p py/julia_env; py/bin/python -c "import juliapkg; juliapkg.resolve()"
  # juliapkg always updates to the newest packages: put the pinned set back and install exactly that
  cp "$E/julia_Manifest.toml" py/julia_env/Manifest.toml; julia/bin/julia --startup-file=no --project=py/julia_env -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'; touch julia_ok; fi
export PYTHON_JULIAPKG_OFFLINE=yes; py/bin/python -c "import pysr"
[ -d bms ] || git clone -q https://bitbucket.org/rguimera/machine-scientist.git bms
git -C bms checkout -q 315b2d05af406e55cd2baac3e9264b3d715cd847
M=micromamba-2.10.0-1.tar.bz2
[ -x bin/micromamba ] || { curl -sSfLO https://conda.anaconda.org/conda-forge/linux-64/$M; echo "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad  $M" | sha256sum -c; tar xjf $M bin/micromamba; }
[ -x mamba/envs/sisso/bin/python ] || MAMBA_ROOT_PREFIX=$NL/mamba ./bin/micromamba create -y -q -n sisso -f "$E/sisso.lock"
cd "$R"; for c in $("$NL/py/bin/python" new_law_drive.py commits); do git cat-file -e "$c^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$c"; done
"$NL/py/bin/python" new_law_drive.py setup; echo SETUP OK
