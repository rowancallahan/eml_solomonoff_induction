#!/bin/bash
# Runs of the time patch (notes/time_patch.md): as start_run.sh, with its own driver, folder and results.   HOST=name bash diag/time_run.sh dev|dry N K [K ..]
cd "$(dirname "${BASH_SOURCE[0]}")/.."; export DRIVER=diag/time_drive.py RES=results/time_patch NL=${NL:-/tmp/time_patch}; exec bash diag/start_run.sh "$@"
