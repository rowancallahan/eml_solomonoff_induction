#!/bin/bash
# after new_law_env/setup.sh (branch synthesis): R env for family_lib.py (R 4.6.2, susieR 0.14.2, BoomSpikeSlab 1.2.7) at ~/miniconda/envs/ref
set -euo pipefail; NL=${NL:-/tmp/newlaw}; E=${REF_ENV:-$HOME/miniconda/envs/ref}
[ -x "$E/bin/Rscript" ] || MAMBA_ROOT_PREFIX=$NL/mamba "$NL/bin/micromamba" create -y -q -p "$E" --file "$(dirname "$(realpath "$0")")/lin_env.lock"
"$E/bin/Rscript" -e 'stopifnot(getRversion() == "4.6.2", packageVersion("susieR") == "0.14.2", packageVersion("BoomSpikeSlab") == "1.2.7"); library(susieR); library(BoomSpikeSlab)'; echo LIN SETUP OK
