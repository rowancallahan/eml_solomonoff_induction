# SISSO++ with sin / cos, capped SIS size, CV one-SE dimension; old BIC rows are in *_bic.jsonl
export NPROC=3
for s in classic wide new_forms nguyen poisson odd autofe linreg srbench0 srbench1; do python grid.py run sissopp $s; echo "DONE $s"; done
# size rule (not package defaults): rows that ran out at rung 2 -> rung 1, else 0
for s in linreg random poisson; do NPROC=2 python grid.py redo sissopp $s fail; echo "DONE rung $s"; done
