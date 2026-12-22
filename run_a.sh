# SINDy / autofeat (1 process: 8 GB each): oom / timeout rows under the degree / steps rule, and rows with a cut equation
export NPROC=1
python grid.py redo autofeat linreg fail; echo "DONE autofeat linreg"
for s in random poisson new_forms fair_term nguyen srbench0 srbench1 wide autofe odd; do for p in sindy autofeat; do python grid.py redo $p $s cut; python grid.py backfill $p $s; python grid.py report $p $s; done; echo "DONE cut $s"; done
python grid.py redo sindy linreg fail; echo "DONE sindy linreg"
for s in random poisson new_forms fair_term nguyen srbench0 srbench1 wide autofe odd; do for p in sindy autofeat; do python grid.py redo $p $s fail; python grid.py report $p $s; done; echo "DONE fail $s"; done
for p in sindy autofeat; do python grid.py backfill $p linreg; done; echo "DONE all"
