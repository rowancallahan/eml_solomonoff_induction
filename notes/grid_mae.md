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

**Which rows.** One source per cell, budgets never mixed inside a cell: the grid file if it is complete, otherwise the older file with the most runs, otherwise the partial grid file. The source is stored in every row. Cells with fewer runs than the suite are marked with their n; compare them with v2 only on the same runs.

**Status of the suites.** All of them are development data. The sealed holdout is not read; seeds >= 900,000 are refused by an assert.
