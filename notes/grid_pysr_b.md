# PySR rows of grid-pysr-b
- Budget: 210 s (120 x host factor 1.75) for results/grid_pysr_{fair_term,random,real}.jsonl and results/real_pysr120.jsonl.
- Possible 15% shortfall: a single host timing after the last fit gave 2.04 (245 s). Single timings at the first calibration spread 1.64 to 2.00. Not rerun.
- No hourly host timings were taken.
- *_raw120.jsonl: unscaled 120 s. *_nofront.jsonl: 210 s rows from before fronts were stored (superseded).
- Real sets: real_grid.one of grid-mae, but 4 persistent workers with a 10 s warm-up fit each instead of one process per fit.
