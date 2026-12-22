# all cells, hard suites first; resumable
for s in new_forms fair_term random nguyen linreg poisson srbench0 srbench1; do for p in sissopp sindy autofeat; do python grid.py run $p $s; done; echo "DONE $s"; done
for s in wide autofe odd; do for p in sindy autofeat; do python grid.py run $p $s; done; echo "DONE $s"; done
