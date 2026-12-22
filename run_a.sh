# SINDy / autofeat: oom / timeout rows under the fixed degree / steps rule (1 process: 8 GB each), then rows with a cut equation
export NPROC=1
for p in sindy autofeat; do python grid.py redo $p linreg fail; echo "DONE $p linreg"; done
for s in random poisson new_forms fair_term nguyen srbench0 srbench1 wide autofe odd; do for p in sindy autofeat; do python grid.py redo $p $s fail; done; echo "DONE fail $s"; done
for s in random poisson new_forms fair_term nguyen srbench0 srbench1 wide autofe odd linreg; do for p in sindy autofeat; do python grid.py redo $p $s cut; python grid.py backfill $p $s; python grid.py report $p $s; done; echo "DONE cut $s"; done
