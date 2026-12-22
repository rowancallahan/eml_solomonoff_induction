# Held-out MAE, methods by suites (branch grid-mae)

Definitions, written and committed before any error was computed. Later changes are listed at the end of this section with their reason.

## Definitions
**Points** (never seen by the fit), two columns.
- *in*: the suite's own test points: classic, wide, new_forms, fair_term, random 2000 uniform points of the input box; autofe 2000; odd its 2000 in-distribution points; poisson its N test points; linreg its 2000 test points; nguyen the 1000 uniform points of `run_paper.grid`.
- *ex*: the suite's own extrapolation points where it has them: odd (all inputs in the upper 30% of the range), random (all inputs in [hi, hi + 0.4 (hi - lo)]).
  All other suites: 2000 new points, seed (run seed, crc32 of suite and case). Every input the truth uses is uniform in [hi, hi + 0.4 (hi - lo)], the rule of the random suite; unused inputs keep their training distribution. The rule depends on the truth and its box only, never on a method.
  linreg inputs are N(0, 1): the range is taken as [-2, 2], so true inputs go to [2, 3.6].

**Error.** MAE against the noise-free truth (real data: the measured y), divided by the MAE of the constant median(y_train) on the same points. 0 = perfect, 1 = no better than a constant.

**Squared error** (`mse_in`, `mse_ex`; real data `score_mse`): mean squared error divided by that of the training median on the same points; failures score 1. Same summaries, prefix `mse_`.

**Failures.** Crash, timeout, out of memory, method not applicable (log fits with y <= 0), or any non-finite prediction in a column: score exactly 1 in that column, for every method. Counted (`n_fail`), never dropped.

**Cell** (suite, method, column): median over runs; capped mean = mean of min(score, 1); share < 0.01; share > 1 (strictly, so a failure is not in it: read it with `n_fail`); n.

**Equations cut in storage.** Some runner files keep only the first 300 or 400 characters of the equation. That is our loss, not the method's failure, and the equation cannot be evaluated. Such runs are counted (`n_cut`). Main numbers score them 1; `*_best` repeats every summary with them at 0. The truth lies between unless a cut run is worse than 1. Cells where the two differ much say nothing about the method.

**Predictions.** Packages: the stored equation with its stored constants. v2: structure only is stored, so its constants are refit on the training data with `rand_diag.parse` and `Model.state` (7f6ec0d, noise family = the stored `rule_noise`). Asserted: the refit reproduces the stored log posterior (to .02) or the stored maxerr wherever a row has one.

**Which rows.** One source per cell, budgets never mixed inside a cell: the grid file if it is complete, otherwise the source with the most runs (ties: the grid file). The source is stored in every row. Cells with fewer runs than the suite are marked with their n; compare them with v2 only on the same runs.

**Real data** (fixed before the run): the 28 datasets, splits and settings of `run_real.py` on paper-benchmarks (columns: in-range test rows; the upper 30% of the main input). Error against the measured y, so 0 is not reachable. 120 s per method; v2 has no budget setting, so it runs up to 900 s and a second line counts every fit over 120 s as failed. These 28 are development data.

**Source rules** (set by the coordinating session, replacing "the source with the most runs" where they apply)
- Of several copies of a grid file, the latest commit counts.
- `operon`: only rows that store their Pareto front, final pick by `operon_pick.py` (description length at the noise sd estimated from the best front member, no truth used). Side columns from the same front: `operon_bic`, `operon_length`. `operon_old`: rows without a front, picked at a fixed noise sd of 1; do not read them as Operon's result.
- `pysr` on classic, wide, autofe, odd, poisson and nguyen: only the reruns with sin / cos (grid-trig-pysr-a, -b). `pysr_old`: the earlier rows.
- BMS's `gamma(z)` is shifted to gamma(z + 1) once, on evaluation; rows that already store the corrected form are not shifted.
- SRBench (54 problems, seed 0, clean and 1% noise): the suite's test split without noise; extrapolation by the same rule, on the range of the sampled inputs. v2 there is an older code version, printed at 6 digits, and is named `v2_fbadc8b`; on the clean set its rows are the 600 s runs plus the runs already solved at 120 s.

**Real data, second run** (`real_grid.py`): main budget 600 s, second view 120 s, both in seconds of the reference host (this host is 2.21 times slower), 12 GB. v2 has no budget setting and runs once; a fit over the budget is a failure. The first run (120 s of raw time, `src` = real_mae) is shown until its rows are replaced.

**Status of the suites.** All of them are development data. The sealed holdout is not read; seeds >= 900,000 are refused by an assert.

**`v2_120`.** v2 may use 300 s, the others 120 s. The line `v2_120` counts v2 runs over 120 s as failed (added after part 1, when the budget turned out to matter).

**`v2new`** (suites: `results/grid_v2new_*.jsonl` on additive-regress, 120 s; real data: `real_runs.jsonl`): the version that always answers at its deadline. Its stored constants are used, not refitted; every row reproduces the runner's own errors to 1e-6.

**`pysr_pick`, `pysr_poisson_pick`**: second pick on the same PySR fits, `pysr_pick.py` of grid-audit unchanged (N log mse + complexity log N on the stored front). Only runs with a stored front: classic 179 of 240, wide 97 of 108, fair_term 56 of 120. Exactness is known here only where both picks are the same equation, so those cells show `?`; the audit grades them. **Operon**: newer files store the MDL pick as `expr` and the BIC pick beside it; my own pick is asserted to be the same. Before 2026-12-22 09:30 the `operon_bic` cell of fair_term was the MDL pick by mistake.

**Joining.** `md5` in `results/grid_mae.jsonl` = first 12 digits of the md5 of the stored equation text (`expr`, SRBench `model`; for Operon picks the chosen front member). Join on it, not on file and seconds: reruns keep both. Nothing is cached, each run of the script scores the current equations.

## Checks
- v2 refits: 414 rows reproduce the stored log posterior (largest gap .005), 528 the stored maxerr (gap 0). One finished classic row has neither. All 1,849 package rows that store the fitted model's R2 are reproduced by their stored equation to 3e-7.
- That check found a conversion bug: BMS's `fac(z)` = z! was stored as `gamma(z)`. It is read as gamma(z + 1) here (one row, autofe). `rand_base.bms` and `baselines_fm` still have it.
- Printed constants are precise enough. Exact rows with a visible error miss a constant (`1.953*log(x1 + x2)` for a true 1.9), mostly gplearn and PySR. The exact criterion frees constants, MAE does not.
- Real data: lasso, gradient boosting and v2 reproduce every R2 of the earlier run on the same splits (25 v2 fits; the other 3 time out).

## Results on the ten suites (state of the grid branches 2026-12-22, about 06:10 UTC)
Written before the source rules above. Current numbers are in the tables. What changed since: Operon with the fixed pick recovers 16 of 16 on odd (v2 15) and 18 of 21 on autofe (v2 18), with errors level with v2; the reruns of PySR lift it to 15 of 21 on autofe and 89 of the first 96 on classic.
All tables: `notes/grid_mae_tables.md`. Below: v2 minus package in capped mean error on the same runs, 90% interval resampling the suite's truths (random: draws). Negative = v2 better, **bold** = v2 worse with the interval above 0.

| suite, package (runs) | in-range, v2 300 s | extrapolation, v2 300 s | in-range, v2 120 s | extrapolation, v2 120 s |
|---|---|---|---|---|
| fair_term, PySR (120) | -.025 [-.042, -.011] | -.033 [-.082, .015] | -.003 [-.024, .029] | -.024 [-.077, .035] |
| fair_term, BMS (120) | -.028 [-.050, -.010] | -.043 [-.085, -.006] | -.005 [-.034, .027] | -.034 [-.081, .010] |
| new_forms, PySR (210) | -.005 [-.010, -.001] | -.021 [-.081, .034] | -.001 [-.010, .011] | -.016 [-.082, .040] |
| new_forms, BMS (194) | -.060 [-.091, -.030] | -.107 [-.177, -.041] | -.055 [-.087, -.025] | -.102 [-.177, -.036] |
| random, PySR (102) | **+.101 [.045, .167]** | +.007 [-.068, .077] | **+.131 [.067, .197]** | +.036 [-.043, .111] |
| random, BMS (102) | +.020 [-.035, .080] | -.039 [-.104, .026] | +.049 [-.013, .113] | -.009 [-.080, .060] |
| nguyen, BMS (36) | +.008 [-.005, .019] | -.048 [-.22, .11] | same | same |
| poisson, BMS (48) | -.076 [-.113, -.039] | -.122 [-.24, .00] | same | same |
| classic, PySR (240) | -.011 [-.022, .001] | -.082 [-.141, -.036] | same | same |
| classic, BMS (98) | -.011 [-.037, .015] | -.047 [-.087, -.014] | same | same |
| wide, PySR (108) | +.002 [-.006, .012] | +.008 [-.016, .033] | same | same |
| wide, BMS (108) | +.003 [-.002, .011] | -.002 [-.011, .006] | same | same |
| autofe, PySR (21) | -.014 [-.022, -.006] | -.045 [-.074, -.018] | +.081 [-.014, .178] | +.050 [-.050, .161] |
| autofe, SISSO++ (21) | -.007 [-.014, -.001] | -.018 [-.052, .004] | +.088 [-.005, .183] | +.076 [-.019, .186] |
| odd, PySR (16) | -.018 [-.033, -.005] | -.006 [-.019, .005] | **+.231 [.042, .432]** | **+.242 [.049, .440]** |
| odd, BMS (16) | -.061 [-.128, -.002] | -.088 [-.223, -.003] | +.187 [-.007, .394] | +.160 [-.082, .410] |

**Where v2 is worse**
- **random**: 18 of 102 runs do not finish (memory or time) and score 1. Median .055 against PySR .071 and BMS .088, but capped mean .22 against .12 and .20.
- By family (17 draws each, in-range median): mult_log v2 .039, PySR .015, BMS .009; lin_odd v2 .238, PySR .170, BMS .432, with 7 of 17 v2 runs failed and none exact. v2 has the lowest median of the three on law, sparse_lin and periodic.
- **odd and autofe at 120 s**: 4 of 16 and 2 of 21 runs are too slow. Its lead there exists only with 300 s.
- **nguyen, in-range**: BMS is better on 27 of 36 runs (v2 on 6), SINDy on 25 (v2 on 9). In extrapolation v2 is worse than a constant on nguyen6 (4.7).
- **wide**: median .002 against 3e-4 (PySR) and 2e-4 (BMS). Many truths have coefficient 1 and no offset; packages can print `x1**2` with zero error, v2 always estimates a scale and an offset. Averages are equal. The same holds for PySR's median of 0 on odd.
- **linreg p1000_n50_int**: 5 of 5 runs score about 1 (no term found).
- **poisson** is poor for everyone: v2 .14 in-range, .28 in extrapolation, 23% of runs worse than a constant there.

**Where v2 is level or better**
- **Exact recovery and MAE disagree on fair_term**: PySR recovers 57, v2 47 of 120, yet v2's median error is .008 against .011. At 120 s the averages are level.
- **new_forms**: level with PySR (65 runs better, 64 worse; exact 163 against 147). Clearly ahead of BMS.
- **classic**: level with PySR in the typical run (.004, .003; 86 better, 73 worse) although it recovers 209 against 143 of 240. It is ahead in extrapolation, through fewer bad runs.
- **poisson**: ahead of every package. It is told the noise family, they are not (except the PySR runs with Poisson loss, which v2 also beats).
- **linreg**: ahead of PySR (20 runs) and of the packages that fail there. No fair comparison yet: see below.

**What limits these comparisons** (partly from `notes/grid_audit.md` on grid-audit)
- Files marked `_raw120` got 120 s of wall time on hosts 1.5 to 2.2 times slower than the reference; v2's times are corrected for that. Reruns are in progress and can only help the packages.
- PySR, SISSO++ and Operon on classic and wide have no sin / cos.
- v2 is told the noise family on random, poisson, wide and autofe.
- Cut equations: SINDy on fair_term, new_forms, random; lasso on random, linreg, odd. These cells are bounds, not results.
- SISSO++, SINDy and autofeat fail on all 60 linreg runs; BMS has only p = 1000 there, out of memory. The sparse linear packages that do well on linreg (susieR, Boom on x) stored no equations.
- Partial: BMS new_forms 194 of 210, classic 98 of 240, linreg 20 of 60; PySR and susieR + pairs linreg 20 of 60; Operon nguyen and new_forms.

**Missing cells** (no stored equations): PySR on nguyen; gplearn on nguyen and linreg; Operon on poisson and linreg; autofeat and SINDy on wide, autofe, odd and poisson; SISSO++ on poisson; susieR (x only) and Boom on linreg. Not scored: "macro", "wide", "sisso" (our own older ports).

## Results on real data (28 DEVELOPMENT datasets)
`real_mae.py`, rows `results/real_mae.jsonl`, per dataset `notes/real_mae_tables.md`. Error against measured y / error of the training median.

| method | in-range median | capped mean | extrapolation median | capped mean | failed |
|---|---|---|---|---|---|
| gradient boosting | .581 | .544 | .608 | .625 | 0 |
| Operon (BIC) | .585 | .566 | .591 | .639 | 0 |
| **v2, up to 900 s** | .695 | .638 | .740 | .694 | 3 |
| BMS | .714 | .660 | .604 | .657 | 0 |
| lasso | .719 | .703 | .668 | .663 | 0 |
| PySR | .748 | .677 | .663 | .619 | 0 |
| gplearn (about 14 s) | .881 | .777 | .952 | .825 | 0 |
| **v2, 120 s like the others** | .965 | .799 | 1.000 | .804 | 11 |

- **At equal time v2 is the worst or second worst method**, behind lasso: 11 of 28 fits take more than 120 s. Difference to lasso +.096 [.020, .180] in-range, +.141 [.059, .228] in extrapolation; to PySR +.122 [.011, .243] and +.185 [.069, .301].
- With 900 s v2 is mid-field. In-range it is worse than gradient boosting (+.094 [.021, .179]) and Operon (+.072 [.004, .151]). Against PySR (-.039 [-.121, .048]), BMS and lasso the average is not clearly different, although v2 is better on more datasets (20 against 5 for PySR, 19 against 6 for BMS).
- In extrapolation at 900 s v2 has the second-worst average; only gradient boosting is better beyond the interval (+.069 [.002, .143]). v2 fails badly on naval propulsion (14.7) and yacht (2.1).
- On the 17 datasets where v2 finishes within 120 s its averages are .669 and .677 (gradient boosting .645, .693; Operon .683, .734; PySR .782, .731). That set is chosen by v2's own speed, so it only shows that time is the main problem, not that v2 would win.
- Settings: Operon picks by BIC. The audit found BIC too complex on the suites; its fronts were not stored here, so another pick needs a rerun. BMS has prior files for up to 10 parameters only at some input counts; for 32 and 21 inputs the 39-parameter file is used with 10 parameters.
