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
- BMS's `gamma(z)` is shifted to gamma(z + 1) once, on evaluation; rows that already store the corrected form are not shifted. Until 23 December three such rows (random, rand_rand, seeds 23, 31, 163) were shifted twice, which made BMS look worse: capped mean MAE on random .174 / .301, now .151 / .285. All other BMS rows with a factorial fit their training data as read.
- SRBench (54 problems, seed 0, clean and 1% noise): the suite's test split without noise; extrapolation by the same rule, on the range of the sampled inputs. v2 there is an older code version, printed at 6 digits, and is named `v2_fbadc8b`; on the clean set its rows are the 600 s runs plus the runs already solved at 120 s.

**Real data, second run** (`real_grid.py`): main budget 600 s, second view 120 s, both in seconds of the reference host (this host is 2.21 times slower), 12 GB. v2 has no budget setting and runs once; a fit over the budget is a failure. The first run (120 s of raw time, `src` = real_mae) is shown until its rows are replaced.

**Status of the suites.** All of them are development data. The sealed holdout is not read; seeds >= 900,000 are refused by an assert.

**`v2_120`.** v2 may use 300 s, the others 120 s. The line `v2_120` counts v2 runs over 120 s as failed (added after part 1, when the budget turned out to matter).

**`v2new`** (suites: `results/grid_v2new_*.jsonl` on additive-regress, 120 s; real data: `real_runs.jsonl`): the version that always answers at its deadline. Its stored constants are used, not refitted; every row reproduces the runner's own errors to 1e-6.

**`pysr_pick`, `pysr_poisson_pick`**: second pick on the same PySR fits, `pysr_pick.py` of grid-audit unchanged (N log mse + complexity log N on the stored front). Only runs with a stored front: classic 179 of 240, wide 97 of 108, fair_term 56 of 120. Exactness is known here only where both picks are the same equation, so those cells show `?`; the audit grades them. **Operon**: newer files store the MDL pick as `expr` and the BIC pick beside it; my own pick is asserted to be the same. Before 2026-12-22 09:30 the `operon_bic` cell of fair_term was the MDL pick by mistake.

**`combined`** (search-additive d0c08b9, 120 s): now the headline version of our method. Rows `grid_combined_*.jsonl` of that branch, scored like v2new; the 28 real sets are its stored fits, rescored here on the same splits. Every row reproduces the runner's own errors. Differences to the packages, same runs: `notes/grid_mae_pairs.md` (`grid_pairs.py`).

**`operon_default`**: Operon's own pick on the same fits, the front member with the smallest stored MDL (noise sd fixed at 1). It is much worse than the fair pick `operon` wherever the data are not on that scale; "ahead of Operon" should hold against both, and against `operon` is the harder test.

**`final1`** (code 6aac3e1, branch search-additive 7450fb9, all ten files): our column, field `eq`; `final1_ic` = `eq_ic`, after the intercept test, a side number. Breadth rows (seeds >= 900,000) are dropped unread. Structure and constants as stored; every run gives the runner's own errors (1e-7). Two failed runs count as error 1: wide I.6.2 seed 1 (crash), SRBench 1% I.50.26 (timeout). Our rows with a true time over 121 s also count as error 1 (the declared rule, as in the audit): new_forms N28 Breit-Wigner|0.01, seeds 0 (123.7 s) and 2 (136.3 s); `why` = late, real errors in `late_errors`, and the lines marked (*) in grid_mae_pairs.md use the real errors. No row of `combined` or `v2new` is over. Paired differences, capped at 1, 90% intervals (grid_mae_pairs.md, real_mae_tables.md, core_mae_tables.md):
- Against `combined`: better in-range on random (-.006 [-.012, -.001]) and linreg (-.019 [-.047, -.000]), better in extrapolation on SRBench 1% (-.061 [-.115, -.013]); no clear difference in MAE in-range elsewhere (new_forms +.009 [-.000, +.026], with the real errors of the late rows +.000). Real data: in-range level (-.005 [-.027, +.017]), extrapolation higher but inside the noise (+.062 [-.014, +.147]).
- Against Operon's fair pick: better on random, poisson, linreg, classic (in-range by .001), autofe. **Worse** on SRBench clean (+.014 [+.001, +.034]; extrapolation +.075 [+.025, +.134]), nguyen in-range (+.014 [+.007, +.023]) and new_forms (+.011 [+.000, +.030]; extrapolation +.038 [+.005, +.076]; with the real errors of the late rows +.002 and +.029). Level on real data.
- Against Operon's default pick: better everywhere in-range; on real data in extrapolation not clearly.
- Against PySR and `pysr_pick`: **worse** on nguyen in-range and SRBench clean in extrapolation (+.070, +.052); better on random, linreg, poisson, classic extrapolation, fair_term.
- Against TabPFN on real data: **worse** in-range (+.071 [+.030, +.114]).
- In-range on wide and SRBench 1% most of the gap to `combined` is the one failed run (without it +.001 and +.005).
- core_poly 720,108-215 (`core_grid.py`, development data): 69 of 108 right, Operon 37, `pysr_pick` 49, BMS 24. An earlier arm of our own, units+factors, had 75 and slightly lower error.

**Joining.** `md5` in `results/grid_mae.jsonl` = first 12 digits of the md5 of the stored equation text (`expr`, SRBench `model`; for Operon picks the chosen front member). Join on it, not on file and seconds: reruns keep both. Nothing is cached, each run of the script scores the current equations.

## Checks
- v2 refits: 414 rows reproduce the stored log posterior (largest gap .005), 528 the stored maxerr (gap 0). One finished classic row has neither. All 1,849 package rows that store the fitted model's R2 are reproduced by their stored equation to 3e-7.
- That check found a conversion bug: BMS's `fac(z)` = z! was stored as `gamma(z)`. It is read as gamma(z + 1) here (one row, autofe). `rand_base.bms` and `baselines_fm` still have it.
- Printed constants are precise enough. Exact rows with a visible error miss a constant (`1.953*log(x1 + x2)` for a true 1.9), mostly gplearn and PySR. The exact criterion frees constants, MAE does not.
- Real data: lasso, gradient boosting and v2 reproduce every R2 of the earlier run on the same splits (25 v2 fits; the other 3 time out).

## Results on the ten suites (state 2026-12-22, about 14:55 UTC)
All cells: `notes/grid_mae_tables.md`. Differences on the same runs with 90% intervals, MAE and MSE: `notes/grid_mae_pairs.md`. Our method is `combined` at 120 s.

| suite (runs) | exact: combined | PySR default | Operon (MDL) | BMS |
|---|---|---|---|---|
| random (102) | 54 | 32 | 31 | 32 |
| fair_term (120) | 66 | 58 | 58 | 46 |
| new_forms (210) | 169 | 148 | 165 | 146 |
| classic (240) | 213 | 177 | 191 | 171 |
| wide (108) | 101 | 88 | 66 | 85 |
| autofe (21) | 18 | 15 | 18 | 9 |
| odd (16) | 15 | 9 | 16 | 11 |
| poisson (48) | 19 | 2 | 17 | 5 |
| nguyen (36) | 20 | 31 | 36 | 31 |
| linreg (60) | 51 | 15 | 18 | 0 |

The error results, combined against each package:

- **Worse on nguyen**: Operon and `pysr_pick` are better in-range (+.014 and +.015, intervals above 0), Operon also in extrapolation (+.104 [.010, .213]). It recovers 20 of 36 against 36 for Operon.
- **new_forms**: Operon slightly better in-range (+.002 [.000, .004]), level in extrapolation. Level with `pysr_pick`, which is closer on 77 runs against 44.
- **classic**: `pysr_pick` is closer in-range on 96 runs against 42, but the averages do not favour it; in extrapolation combined is better (-.024 [-.047, -.005]). So PySR is a little better in the typical run and has more bad ones. Against Operon the in-range lead is only .001.
- **odd, autofe**: averages level with `pysr_pick`, which is closer on more runs.
- **fair_term**: level with Operon in error although combined recovers more; ahead of both PySR picks.
- **random**: ahead of PySR (either pick), Operon and BMS in-range. In extrapolation ahead of PySR and BMS; against Operon -.040 [-.081, .001].
- **poisson**: ahead of BMS, Operon in-range and the PySR default; against `pysr_pick` -.031 [-.064, .003]. Our method is told that the data are counts, the packages are not.
- **wide**: ahead of Operon. In-range BMS is closer on 41 runs against 18, but the averages are level.
- **linreg**: far ahead of PySR and BMS (20 of 60 BMS runs fail on memory), and ahead of Operon: in-range -.171 [-.331, -.021], extrapolation -.210 [-.371, -.051].

**SRBench, 54 problems, seed 0** (120 reference seconds, combined from additive-regress 2862291; full-precision `constants` with `key`, each row reproduces the runner's own R2). SRBench's own strict check, clean / 1% noise: combined 31 / 11, PySR default 36 / 26; it rounds constants to 3 decimals, so a right formula with unrounded constants fails it. The audit grades the same formulas separately (33 / 28 for combined).
- **PySR is ahead on clean data in extrapolation**: combined +.063 [.001, .131] against the default pick, +.045 [-.025, .121] against `pysr_pick`; it is closer on 16 to 17 runs against 7. In-range +.006 and +.007, not clear.
- With 1% noise level with both picks (in-range +.002 and -.014, extrapolation +.018 and +.015, no interval excludes 0).
- BMS (rerun at 120 reference s, branch grid-bms-a bb53a96, instead of the old 120 wall seconds; 20 and 18 of 54 right): `combined` is ahead on both levels, in-range -.066 [-.100, -.035] and -.098 [-.141, -.059], extrapolation -.079 [-.156, -.006] and -.105 [-.185, -.028]. `final1`: in-range -.064 [-.099, -.034] and -.078 [-.117, -.042], extrapolation -.072 [-.117, -.031] and -.165 [-.239, -.100]. At 1% noise the in-range MSE of `final1` is not clearly lower (-.009 [-.031, .015]).
- **Operon is ahead on both** (rows of grid-trig-operon 1e4672d, MDL pick from the stored front): clean +.011 [.004, .019] in-range, +.068 [.004, .137] in extrapolation; 1% noise +.008 [.000, .017] and +.065 [.012, .123]. It is closer in-range on 17 and 19 runs, combined on 2 and 5. By SRBench's strict check Operon solves 20 and 9 of 54.
- Bad runs of combined on clean data: feynman_I_44_4 (extrapolation error 2e6), II_6_15b (not finite), shearflow1, I_12_11.

**What limits these comparisons**
- Averages are capped at 1 and are moved by few bad runs; the counts of closer runs often point the other way. Both are in the pairs table.
- Columns ending in `_old` are rows replaced by reruns. `_raw120` sources had 120 s of wall time on slower hosts. The source and budget of each cell are listed at the end of the tables file.
- Our method is told the noise family on random, poisson, wide and autofe.
- BMS on linreg: 20 of 60 runs fail on memory (all at p = 1000, 13.8 GB even when run alone) and score 1.
- TabPFN (seed 0, a reference only; a run over 600 s counts as failed). On random, 86 of 102 draws were run, 5 of them over the cap; 16 are left out to save time, every second one per training-set size from 10,000 cells (rows x inputs) on, chosen by position. On linreg all 6 cases tried hit the cap (100 inputs with 2,000 rows, 500 and 1000 inputs with 50 rows); the 6 with 250 or more inputs and 2,000 rows were not run. That cell says nothing about its accuracy.
- Cut equations (lasso on random, odd, poisson, SRBench; autofeat on 40 classic runs) are bounds, not results. SINDy is stored in full since 14:45 UTC; its cells before that were bounds and looked much worse than they are (odd: in-range average 1.0 before, .09 now). SINDy on poisson is being rerun (42 of 48).
- All suites are development data for our method.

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

SINDy, autofeat, SISSO++, spike-and-slab, boom and susieR are in the tables file. All are worse than combined in-range, with intervals clear of 0 (SISSO++ -.089 [-.148, -.036], autofeat -.055 [-.113, -.007], SINDy -.098 [-.161, -.045]).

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

## Rebuilding every table
`python grid_mae.py` (all suites, about 4 min on 4 cores; rows of other branches are fetched), then `python grid_mae.py table > notes/grid_mae_tables.md`. Pairs, appended to notes/grid_mae_pairs.md: `python grid_pairs.py A pysr pysr_pick operon operon_default bms gplearn sindy autofeat sissopp tabpfn` for A = `final1 final1_ic combined`, `final1_ic combined`, `combined v2new`. Real data: `real_grid.py pull`, `rows`, then `table`, `paired`, `paired v2new`, `paired final1`, `paired final1_ic`, `paired combined`, `causes final1`, `causes combined`, `causes v2new` into notes/real_mae_tables.md. core_poly: `core_grid.py` (CORE_DIR = checkout of core-poly).
State at the end of this session: SINDy on poisson has 42 of 48 rows; gplearn on real data is the old unscaled run.
