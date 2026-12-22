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

**`combined`** (search-additive d0c08b9, 120 s): now the headline version of our method. Rows `grid_combined_*.jsonl` of that branch, scored like v2new; the 28 real sets are its stored fits, rescored here on the same splits. Every row reproduces the runner's own errors. Differences to the packages, same runs: `notes/grid_mae_pairs.md` (`grid_pairs.py`).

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
Rows `results/grid_mae_real.jsonl`, script `real_grid.py`, all tables `notes/real_mae_tables.md`. Error against measured y / error of the training median, capped at 1 in the averages; a failed fit counts 1. Budgets are seconds of the reference host. Our method: `combined` (search-additive d0c08b9, 120 s); `v2new` = speed 0de6748; `v2` = 7f6ec0d, no time limit setting.

Averages, in-range / extrapolation:

| method | MAE, 120 s | MSE, 120 s | MAE, 600 s | MSE, 600 s |
|---|---|---|---|---|
| **combined** | .552 / .571 | .376 / .442 | not run | not run |
| v2new | .565 / .628 | .390 / .515 | .559 / .634 | .387 / .535 |
| v2 | .730 / .771 (8 timeouts) | .601 / .687 | .605 / .661 (2 timeouts) | .447 / .568 |
| Operon (MDL pick) | .562 / .603 | .383 / .496 | .561 / .610 | .399 / .482 |
| PySR (`pysr_pick`) | .602 / .580 | .427 / .443 | .609 / .582 | .431 / .447 |
| PySR (default pick) | .645 / .613 | .469 / .477 | .625 / .604 | .441 / .465 |
| BMS | .624 / .628 | .439 / .492 | .599 / .574 | .418 / .427 |
| ridge | .692 / .664 | .508 / .540 | same | same |
| lasso | .703 / .663 | .513 / .539 | same | same |
| TabPFN (no equation) | .477 / .558 (1 timeout) | .310 / .406 | .466 / .541 | .290 / .380 |
| gradient boosting (no equation) | .544 / .625 | .351 / .478 | same | same |

SINDy, autofeat, SISSO++, spike-and-slab, boom and susieR are in the tables file. All that are complete are worse than combined, with intervals clear of 0 in-range.

combined at 120 s minus the other at 120 s, MAE, [90% interval over datasets], and sets where combined is better / worse by more than .02:

| | in-range | sets | extrapolation | sets |
|---|---|---|---|---|
| TabPFN | **+.075 [.047, .105]** | 1 / 20 | +.012 [-.034, .061] | 12 / 12 |
| gradient boosting | +.008 [-.018, .034] | 10 / 10 | -.054 [-.105, .001] | 15 / 6 |
| Operon (MDL) | -.010 [-.029, .012] | 10 / 4 | -.032 [-.095, .026] | 11 / 5 |
| PySR (`pysr_pick`) | -.050 [-.096, -.012] | 17 / 3 | -.009 [-.068, .049] | 11 / 10 |
| BMS | -.071 [-.105, -.037] | 18 / 2 | -.057 [-.119, .006] | 14 / 5 |
| ridge | -.140 [-.201, -.084] | 17 / 3 | -.093 [-.162, -.029] | 15 / 4 |
| v2new | -.012 [-.022, -.005] | 7 / 0 | -.057 [-.115, -.009] | 7 / 3 |

**Where our method is worse or not shown to be better**
- TabPFN is clearly better in-range, on 20 of 28 sets.
- Level with Operon and gradient boosting. In extrapolation no lead over Operon, PySR or BMS is shown.
- grid_stability: SINDy scores .24 / .23 and autofeat .27 / .22, v2new .43 / .38. The package libraries contain a structure that our search misses.
- Bad extrapolation: naval propulsion 14.7 and no2 1.27, the same as v2new.

**Where it is better**: in-range against PySR (either pick), BMS and every linear method; against ridge and lasso also in extrapolation. The gain over v2new in extrapolation is mostly yacht (2.07 to .36) and california (1.25 to .37).

**Time.** v2new gains almost nothing from 600 s. BMS gains most.

**Why combined trails the best method** (in-range, rules in `real_grid.py causes`; packages at 600 s, combined at 120 s): another method has a better equation 11 sets, no equation is better, only TabPFN or boosting, 7, level 7, a linear method with more inputs is better 3. The first number grew when SINDy and autofeat were added.

**Do short formulas reach TabPFN?** Within 5% of its in-range error: 11 of 28 sets with at most 20 nodes, 13 with at most 40. This takes the best on the test rows out of all stored formulas and fronts, so it shows existence and favours the formulas.

**Limits**
- PySR's 120 s fits ran in warmed-up workers: Julia's compile time is not charged. At 600 s it is.
- SINDy, autofeat, SISSO++ and spike-and-slab have no time setting: one fit, failed if over the budget. SINDy's library leaves out columns that are zero everywhere, autofeat gets no input that is constant in training; without this they crash on 3 sets each. autofeat still fails on cpu_activity (infinite features).
- gplearn has only the old run of 120 s wall time (`gplearn_unscaled`).
- All 28 sets were used to develop v2, v2new and combined. The packages were not tuned on them.
