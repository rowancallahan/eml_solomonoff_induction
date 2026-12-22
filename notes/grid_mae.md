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

**Real data** (fixed before the run): the 28 datasets, splits and settings of `run_real.py` on paper-benchmarks (columns: in-range test rows; the upper 30% of the main input). Error against the measured y, so 0 is not reachable. 120 s per method; v2 has no budget setting, so it runs up to 900 s and a second line counts every fit over 120 s as failed. These 28 are development data.

**Change during the real-data run**, before any Operon row existed: Operon's final formula is picked by BIC, not by training MSE as in `run_real.py`.

**Operon cells of the ten suites are provisional.** Those runs used pyoperon's default pick, a description length that assumes a noise sd of 1 (checked in its source: `uncertainty` defaults to [1]). For targets of order 1 that favours formulas that are too simple. The runs are being redone elsewhere; until then read "v2 better than Operon" as unproven.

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

## Results, part 2: nguyen, poisson, linreg, classic, wide, autofe, odd
Extra checks: all v2 structures with a stored log posterior reproduce it (731 rows, to .005), all nguyen, wide and odd grid rows the stored maxerr (160 rows), all 48 poisson rows the stored test deviance. For the 1,835 package rows that store the test R2 of the fitted model, the stored equation reproduces it to 3e-7. This check found one conversion bug: BMS's `fac(z)` = z! had been stored as `gamma(z)`; it is read as gamma(z + 1) here (one row, autofe).

v2 minus package, capped mean error, same runs, 90% interval resampling the suite's truths; negative = v2 better.

| | in-range | extrapolation |
|---|---|---|
| classic, PySR (240) | -.011 [-.023, .000] | -.082 [-.136, -.035] |
| classic, Operon, a few s, no sin / cos (240) | -.19 [-.26, -.12] | -.29 [-.39, -.20] |
| classic, SISSO++ (240) | -.041 [-.077, -.013] | -.23 [-.31, -.16] |
| wide, PySR (108) | +.002 [-.006, .013] | +.008 [-.015, .033] |
| wide, BMS (108) | +.003 [-.002, .010] | -.002 [-.011, .007] |
| autofe, SISSO++ (21) | -.007 [-.014, -.001] | -.018 [-.053, .004] |
| autofe, PySR (21) | -.018 [-.027, -.008] | -.058 [-.104, -.018] |
| odd, Operon (16) | -.007 [-.018, .000] | -.010 [-.028, .003] |
| odd, PySR (16) | -.019 [-.039, .001] | -.006 [-.020, .006] |
| nguyen, BMS (36) | +.008 [-.005, .020] | -.05 [-.22, .11] |
| poisson, BMS (48) | -.076 [-.112, -.039] | -.12 [-.24, .00] |

- **nguyen: BMS is better in-range on 27 of 36 runs, v2 on 6** (medians .004, .012), and recovers 29 against 19. In extrapolation both fail often: v2 is worse than a constant on nguyen6 (4.7) and poor on nguyen5, 10 and 3.
- **classic: v2 and PySR are level in the typical run** (medians .004 and .003; 86 better, 73 worse) although v2 recovers 209 and PySR 143 of 240. The gain shows in extrapolation, through fewer bad runs.
- **wide: PySR and BMS have the lower median** (3e-4 and 2e-4, v2 .002; v2 worse on 36 and 40 of 108, better on 21 and 18). Many truths there have coefficient 1 and no offset. These packages can print `x1**2` with zero error; v2 always estimates a scale and an offset. Capped means are equal.
- odd: the same effect (PySR median 0). v2 has no bad run in either column.
- poisson: v2 leads, but the level is poor for all: v2 median .14 in-range and .28 in extrapolation, 23% of runs worse than a constant there. p = 50, N = 100 is the weak spot (.65, .51). BMS and gplearn minimise squared error on counts.
- linreg: v2 .015. All 5 p1000_n50_int runs score about 1 (v2 returns no term). **No comparison is possible**: no baseline equations are stored, and the 20 BMS runs so far are all p = 1000 and ran out of memory.
- "Exact" old rows can still explode outside the box: SISSO++ and SINDy on classic were scored without a dead-term test, and a tiny leftover term reaches errors of 1e2 to 1e6 there.
- v2 rows: classic, autofe, linreg and poisson come from the older run of the merged code (`v2_*.jsonl`, same scores under 7f6ec0d as asserted). They are replaced when the grid files are complete.

**Missing cells** (no stored equations): nguyen for PySR, Operon, gplearn and all others but BMS; linreg for everything but v2; SISSO++, SINDy, autofeat on random; autofeat and SINDy on wide, autofe, odd; Operon on new_forms and poisson; PySR with squared error on poisson; the linear packages on new_forms, wide, nguyen, poisson. "macro", "wide" and "sisso" are our own older ports and are not scored.
