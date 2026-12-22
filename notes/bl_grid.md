# Baseline grid (bl-grid)
Fills the blank (suite, method) cells of the comparison heatmap. Driver `bl_grid.py` (one job = suite, case, seed, method), rows `results/blgrid_*.jsonl`
(fields suite, case, seed, method, exact, r2, secs, expr; odd also r2_ext). Per-case tables: `notes/bl_grid_tables.md` (`python bl_grid.py table`).
4 cores, OMP threads 1, 4 processes (macro: 1 process, see below).

## Setup
- Suites as in graph-v2 `bench_suites.py` / `bench_unified.py`: wide 108, autofe 21 (p 5, N 1000, SNR 10, 7 truths x 3 seeds), single 19, ode 8 (one row per state equation),
  odd 16 (`bench_odd.py`, bl-tabpfn 744103b), poisson 48 (`bench_poisson.py`, branch poisson).
- Packages: PySR 2.x (pip, Julia via juliapkg), SISSO++ 1.2.6, susieR, BoomSpikeSlab (conda-forge env `ref`, R 4.5), pyoperon, gplearn, BMS (bitbucket rguimera/machine-scientist), NumPyro.
- Budgets (as classic): PySR 120 s serial (ops + - * / exp log sqrt square, maxsize 30); Operon 60 s (`baselines_fm.m_operon`); BMS 120 s (bl-bms); SISSO++ rung 2, dims 1-3, BIC;
  gplearn = classic settings (`bench_classic.run_gplearn`); macro = `macro_eml.posterior` (classic macro column).
  odd / autofe: BoomSpikeSlab, susieR L = max(10, p/10), spike-and-slab (NumPyro, `baselines_fm.spike_slab`) on x; susieR+pairs (same L) and LassoCV on [x, all x_i x_j].
  poisson: PySR with the Poisson deviance as elementwise loss (120 s); sklearn PoissonRegressor (L2, 5-fold CV, as bench_poisson); Poisson GLM on [x, x_i x_j]
  (unpenalized statsmodels at p = 3; at p = 50 there are 1275 columns > N, so the L2 PoissonRegressor CV is used).
- Exact = every float of the returned formula refit (LM) to the noiseless mean on the suite's check set, max rel. error < tol (wide 1e-8, others 1e-6, as bench_suites), and
  every float except a top-level intercept matters (scaling it by 1 + 1e-4 changes the mean; = "no root refitting to ~0"). Macro: its own refit (`macro_eml.refit`, as classic).
  r2 = test R^2 against the noiseless mean (wide/single/ode: check grid; autofe: Xt; odd: in-distribution Xi, r2_ext on the extrapolation box; poisson: test mean).

## Summary (exact runs, median test R^2). v2 = graph-v2 from the current heatmap, for reference.
| suite (runs) | v2 | PySR | Operon | BMS | SISSO++ | gplearn | macro | Boom | susieR L=p/10 | spike-slab | susieR+pairs | lasso (pairs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wide (108) | 93 | 84, 1.000 | 56, 1.000 | 84, 1.000 | 25, 1.000 | 50, 0.999 | 88, 1.000 | | | | | |
| single (19) | 8 | 8, 1.000 | 5, 0.998 | 7, 1.000 | 0, 0.997 | 0, 0.994 | 7, 1.000 | | | | | |
| ode (8) | 8 | 5, 1.000 | 5, 1.000 | 8, 1.000 | 3, 1.000 | 4, 0.998 | 8, 1.000 | | | | | |
| autofe (21) | 18 | 10, 0.999 | 3, 0.999 | 9, 1.000 | 1, 1.000 | 0, 0.968 | not run (OOM) | 3, 0.963 | 3, 0.963 | 3, 0.963 | 2, 0.993 | 0, 0.993 |
| odd (16) | 15 | 11, 1.000 | 14, 1.000 | 11, 1.000 | 2, 1.000 | 4, 0.921 | not run (OOM) | 0, 0.904 | 0, 0.904 | 0, 0.904 | 0, 0.980 | 0, 0.987 |

odd extrapolation R^2 (median): PySR 1.000, Operon 1.000, BMS 1.000, SISSO++ 0.991, gplearn 0.16, linear Bayesian -3.4, susieR+pairs -0.29, lasso -0.33.

| poisson (48) | v2 | PySR (Poisson loss) | sklearn PoissonRegressor | GLM on pairs |
|---|---|---|---|---|
| exact, median R^2 | 22 | 0, 0.779 | 0, 0.874 | 0, 0.867 |

Median secs: PySR 120, BMS 120, Operon 3-13, SISSO++ 1-32, gplearn 5-6, macro 18-19, linear 0-4, sklearn / GLM < 1.

## Verdict
- v2 has the most exact recoveries on every suite here, tied on single (8, PySR 8) and ode (8, BMS 8, macro 8); on wide macro (88) and PySR/BMS (84) are close to v2 (93).
- odd: Operon 14/16 is close to v2 15/16; PySR and BMS 11/16. All extrapolate as well (median R^2 1.000) as v2 should. Linear Bayesian baselines recover none (no odd term expressible);
  susieR+pairs finds the true pairs on lin+1.5x1x2 / 3lin+2inter but always adds one small spurious product (0/4).
- autofe: v2 18/21 vs PySR 10, BMS 9; the linear baselines only get the linear truth (3/3 Boom, susieR, spike-slab); lasso never (it keeps small extra products).
- poisson: no baseline recovers any structure (0/48). PySR's default model selection ("best") with the deviance loss picks short forms (e.g. exp(x1) without scale), so its R^2 is worse than
  sklearn's. sklearn / GLM never select (all inputs kept), so they cannot be exact by construction; they are, however, competitive in R^2 where a log-linear model is right.
- R^2 does not separate the methods on wide/single/ode (most medians >= 0.998); exact recovery does.

## Deviations / not run
- macro on autofe (p 5, N 1000) and odd (p 10, N 1000): not run. One p = 5, N = 1000 fit exceeded the 15 GB machine (OOM-killed; p = 4, N = 300 needs 3.7 GB). Same limit as notes/grammar_ablation.md.
- BMS at p = 10 (odd): no nv10 prior file; the nv12/np12 prior is used.
- SISSO++: SIS 20 instead of 100 when an input is <= 0 (ODE states): with log/sqrt invalid, fewer than 100 features exist and SISSO++ aborts. On single, BIC often keeps a tiny
  1/log(x1) term (singular at x = 1, hence R^2 nan on the grid): 0/19.
- single: the check target is the noiseless mean of y (1 + 2 (f - mean)/sd), not f itself; refit floats make the two equivalent only when the formula has a free scale and intercept.
- Poisson: PySR's built-in Poisson loss acts on a log-mean output, so a custom deviance loss on the mean is used. GLM-on-pairs exact check needs more check points than constants: false at p = 50.
- Exactness is stricter than the classic baseline columns (bench_classic.refit_sympy has no dead-constant test); intercepts are free, as in bench_unified.check.
- Three worker crashes (BMS gamma in lambdify, gplearn check set, SISSO++ SIS size) were fixed and the affected jobs rerun; no job is counted twice.

## Operon on new_forms (210 runs), driver grid_run.py from grid-operon-gplearn d511e94
Run in a checkout of grid-operon-gplearn d511e94 (grid_run.py, grid_pick.py and operon_pick.py from grid-audit 745e735 are copied here for the record; they import that branch's modules).
120 s x host factor (1.776 at start, hourly 1.435 / 1.687), 4 fits in parallel, single-threaded; full Pareto front stored (17 decimals). `results/grid_operon_new_forms.jsonl`:
exact = MDL pick (operon_pick, noise sd from the best front member), exact_bic = the driver's BIC pick, exact_len = N log mse + length log N, front_exact = any front member exact.
| noise | runs | exact (MDL) | exact_bic | exact_len | front_exact |
|---|---|---|---|---|---|
| 0.01 | 105 | 85 | 38 | – | 93 |
| 0.05 | 105 | 80 | 20 | – | 90 |
| all | 210 | 165 | 58 | 159 | 183 |
Median secs 119.9 (host-normalised; raw 202). One run (N10 Gaussian peak, 0.01, seed 1) had 2 front members whose 17-decimal string does not reproduce the stored mse
(0.00000000000000000 * exp(41.9 * ...)); they are dropped before the pick (`dropped` field).

## gplearn at full precision (classic, wide, odd, autofe)
`gplearn_full.py SUITE` rebuilds the formula from gplearn's node list with repr constants (str(program) rounds to 3 decimals). Settings unchanged (bench_classic.run_gplearn:
defaults, no time cap; random_state = seed on classic, 0 on the bl_grid suites, as the stored columns). Rows `results/grid_gplearn_{classic,wide,odd,autofe}.jsonl`.
| suite | runs | exact (bl_grid.exact) | recovered (refit_sympy) | old 3-decimal column | differs |
|---|---|---|---|---|---|
| classic | 240 | 25 | 31 | 31 recovered | 29 |
| wide | 108 | 50 | – | 50 | 7 |
| odd | 16 | 4 | – | 4 | 4 |
| autofe | 21 | 0 | – | 0 | 0 |
Same programs as before (same seeds); counts are unchanged because the exactness checks refit every float. `differs` = the unprotected formula does not reproduce
gplearn's protected prediction on the check set (protected div / log / inv). classic: 1 run printed 1/0 (status invalid). nguyen (36) and linreg (60) already had
full-precision rows: origin/report results/grid_gplearn_nguyen.jsonl, results/grid_gplearn_linreg.jsonl (gap_gplearn.py).

## BMS at 120 reference s x host factor 1.491 = 179 s (random, real data, linreg)
Host factor: 4 parallel `rand_like.py fair_term 109` (median 30.3 s / 20.3 s), `results/grid_host_bl-grid.jsonl`.
- random (102): grid_bms_rf.py of grid-bms-b 14ea20d (rand_base with fac = gamma(z+1), as grid-bms-c), plus bms_raw (BMS string, parameters). `results/grid_bms_random120.jsonl`: 32 exact, 1 empty.
- real data (28): `bms_real.py` = grid-mae real_mae.py (loader, split, prior choice, scoring) with max_time 179 s, repr parameters. `results/grid_bms_real120.jsonl`: all ok, median MAE ratio in-range 0.687, extrapolation 0.590.
- linreg (60): `bms_linreg.py` = baselines_fm.lin_bms / job_lin at 179 s. `results/grid_bms_linreg120.jsonl`: 40 ok (p 100-500), 0 exact support, median test R^2 0.25.
  p = 1000 (20 rows, status oom): one fit used > 13.8 GB of the 15 GB machine and was killed, also alone; not run. The p = 500 rows were rerun 2 at a time after 4 parallel fits ran out of memory,
  so those fits had more CPU per wall second than the 4-way-load calibration assumes (secs median 208 incl. scoring).
