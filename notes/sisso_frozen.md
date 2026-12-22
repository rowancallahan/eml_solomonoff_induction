# SISSO++ settings fixed for the new-law test (no run on its seeds from this branch)
Package: sissopp 1.2.6 (conda-forge, build py313h8b23fff_4), Python 3.13.16, numpy 2.5.5.
Driver: `sisso_dims.py X.npy y.npy fit|cv [rung]` (prints `OUT <json>`); rung fallback `grid.job`, dimension choice `grid.one_se`.

- Operators: add, sub, mult, div, sq, sqrt, exp, log, inv, sin, cos. No cube / cbrt / abs (none added as "powers" beyond sq and inv).
- n_dim 3. max_rung 2 (n_rung_store 1, n_rung_generate 1); on timeout or out-of-memory rung 1 (store 0, generate 1), then rung 0 (0, 0). Size only.
- n_sis_select: 10 if p = 1, else 20 if any input <= 0, else 100; capped at (features that exist) // 3 for p <= 2 or rung 0.
- Dimension: 5-fold CV (permutation seed 0), smallest dimension with mean MSE <= minimum + 1 SE of the minimum.
- Limits: 120 reference seconds (x host factor) on the main fit, CV folds after it (limit 5x), 8 GB address space, 1 thread.

These are not package defaults. sin / cos and the CV rule were chosen after results on the earlier grid (CV rule: audit draws, seed 50).
## Fit check (old fair_term sets, N = 300, seed 0, rung 2)
p = 1: 0.9-1.3 reference s; p = 2: 10.0-10.8; p = 3: 10.7-11.3; p = 4: 9.6-13.0; peak RSS 0.17 GB.
All 120 fair_term and 240 classic rows: no timeout, main fit <= 15.6 reference s, CV <= 60 s.
