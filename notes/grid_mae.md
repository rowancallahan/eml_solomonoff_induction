# Held-out MAE, methods by suites (branch grid-mae)

Definitions, written and committed before any error was computed. Later changes are listed at the end of this section with their reason.

## Definitions
**Points** (never seen by the fit), two columns.
- *in*: the suite's own test points: classic, wide, new_forms, fair_term, random 2000 uniform points of the input box; autofe 2000; odd its 2000 in-distribution points; poisson its N test points; linreg its 2000 test points; nguyen the 1000 uniform points of `run_paper.grid`.
- *ex*: the suite's own extrapolation points where it has them: odd (all inputs in the upper 30% of the range), random (all inputs in [hi, hi + 0.4 (hi - lo)]).
  All other suites: 2000 new points, seed (run seed, crc32 of suite and case). Every input the truth uses is uniform in [hi, hi + 0.4 (hi - lo)], the rule of the random suite; unused inputs keep their training distribution. The rule depends on the truth and its box only, never on a method.
  linreg inputs are N(0, 1): the range is taken as [-2, 2], so true inputs go to [2, 3.6].

**Error.** MAE against the noise-free truth (real data: the measured y), divided by the MAE of the constant median(y_train) on the same points. 0 = perfect, 1 = no better than a constant.

**Failures.** Crash, timeout, out of memory, method not applicable (log fits with y <= 0), or any non-finite prediction in a column: score exactly 1 in that column, for every method. Counted (`n_fail`), never dropped.

**Cell** (suite, method, column): median over runs; capped mean = mean of min(score, 1); share < 0.01; share > 1 (strictly, so a failure is not in it: read it with `n_fail`); n.

**Equations cut in storage.** Some runner files keep only the first 300 or 400 characters of the equation. That is our loss, not the method's failure, and the equation cannot be evaluated. Such runs are counted (`n_cut`). Main numbers score them 1; `*_best` repeats every summary with them at 0. The truth lies between unless a cut run is worse than 1. Cells where the two differ much say nothing about the method.

**Predictions.** Packages: the stored equation with its stored constants. v2: structure only is stored, so its constants are refit on the training data with `rand_diag.parse` and `Model.state` (7f6ec0d, noise family = the stored `rule_noise`). Asserted: the refit reproduces the stored log posterior (to .02) or the stored maxerr wherever a row has one.

**Which rows.** One source per cell, budgets never mixed inside a cell: the grid file if it is complete, otherwise the source with the most runs (ties: the grid file). The source is stored in every row. Cells with fewer runs than the suite are marked with their n; compare them with v2 only on the same runs.

**Status of the suites.** All of them are development data. The sealed holdout is not read; seeds >= 900,000 are refused by an assert.

## Checks
- v2 refit: all 414 fair_term, new_forms and random structures reproduce the stored log posterior (largest gap .005; assert at .02).
- Printed constants are not a source of error: exact rows have median error .001 to .006 on fair_term and new_forms. The exact rows that stand out (29 of 484, half of them gplearn) print at least 4 and mostly 7 to 16 digits. They miss a constant: `1.953*log(x1 + x2)` for a true coefficient of 1.9, or PySR's `log(243.9*x1**2)`. The exact criterion frees the constants, MAE does not.
- "Exact" is about structure. An exact row can still have a large MAE when data are few and noisy (random: up to .26), and more so in extrapolation.

## Results, part 1: fair_term, new_forms, random
All tables: `notes/grid_mae_tables.md` (`python grid_mae.py table`). Differences are v2 minus package in capped mean error on the same runs, 90% interval resampling laws (random: draws); negative = v2 better.

| | in-range | extrapolation |
|---|---|---|
| fair_term, PySR (120) | -.025 [-.042, -.011] | -.033 [-.082, .015] |
| fair_term, BMS (120) | -.028 [-.051, -.010] | -.043 [-.083, -.007] |
| fair_term, Operon (120) | -.18 [-.26, -.11] | -.16 [-.21, -.10] |
| new_forms, PySR (70) | -.023 [-.053, -.005] | -.022 [-.091, .047] |
| new_forms, BMS (106, partial) | -.066 [-.12, -.02] | -.11 [-.24, .00] |
| random, PySR (102) | **+.096 [.037, .156]** | +.033 [-.034, .106] |
| random, Operon (102) | **+.085 [.027, .151]** | +.006 [-.066, .078] |
| random, BMS (40, partial) | -.093 [-.14, -.05] | -.11 [-.19, -.03] |

- **random: v2 is worse than PySR and Operon in capped mean error**, because 18 of its 102 runs do not finish (memory or time) and score 1. Median: v2 .055, PySR .067, Operon .089 in-range. On the 84 draws v2 finishes, capped mean .058 against .119 and .141 (a selected set, so not a fair overall score).
- Worst v2 families: lin_odd (median .238, Operon .103; extrapolation .393 against .108, and plain spike-and-slab .226), where 7 of 17 runs fail and none is exact; mult_log (.039, PySR .017; 5 of 17 fail).
- **fair_term: exact recovery and MAE disagree.** PySR recovers more (57 against 47 of 120), v2 has the lower in-range error (median .008 against .011). v2 often returns a wrong formula that is close on the box. In extrapolation the two medians are .010 and .011.
- new_forms: v2 and PySR are tied on the 70 shared runs (23 better, 24 worse in-range). v2's advantage there is in rare bad runs, not in the typical one.
- Budgets differ: v2 up to 300 s; grid rows 120 s; PySR on new_forms and PySR, Operon, BMS on random 60 s. With v2 cut at 120 s (7 more runs fail in all) the capped means rise from .016 / .009 / .224 to .039 / .014 / .253 in-range. The PySR difference on fair_term is then about zero.
- v2 is told the noise family (or picks it by the domain rule). The packages minimise squared error.
- SINDy, and lasso on random, cannot be judged: about half of their equations were cut in storage.
