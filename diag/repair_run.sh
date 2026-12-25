#!/bin/bash
# Runs of the repair test (notes/time_repair.md): start_run.sh with its own driver, folder and results.   HOST=name bash diag/repair_run.sh test|dry N K [K ..]
cd "$(dirname "${BASH_SOURCE[0]}")/.."; export DRIVER=diag/repair_drive.py RES=results/time_repair NL=${NL:-/tmp/time_repair}; git fetch -q origin synthesis; exec bash diag/start_run.sh "$@"
