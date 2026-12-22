# SISSO++ with sin / cos, capped SIS size, CV one-SE dimension; old BIC rows are in *_bic.jsonl
export NPROC=3
for s in random fair_term new_forms classic wide autofe odd nguyen poisson srbench0 srbench1; do python grid.py run sissopp $s; echo "DONE $s"; done
