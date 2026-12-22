# Linear packages on the comparison suites (branch grid-linear)
Code: `lin_grid.py` (`run SUITE`, `check`, `table`); fits go through `bl_grid.m_lin` / `bl_ref.py`. susieR 0.14.2, BoomSpikeSlab 1.2.7, scikit-learn 1.10.0.
Rows: `results/grid_{boom,susier,lasso}_SUITE.jsonl`. 120 s wall per fit, 1 thread, 4 processes, 3.5 GB address space per fit.

- Methods: boom, susier_Lp (x); susier_pairs, lasso ([x, x_i x_j]); `_log` = log x -> log y, status `nonpositive` (counted as not recovered) if any x or y <= 0.
- linreg (60 each): boom 29, susier_Lp 24, susier_pairs 0, lasso 0, lasso_x 0 exact. boom / susier_Lp / lasso_x come from `lin_x.py` and carry held-out `rel_mae`(`_ex`) and `rel_mae_avg`(`_ex`).
  susier_pairs / lasso oom cases were rerun one at a time with 12 GB (`mem_gb` = 12): none finishes (susier_pairs 40 oom, 20 timeout; lasso 10 oom, 10 timeout). The 9 empty lasso rows are LassoCV choosing no term (N = 50).
- Real data: `results/real_{pysr,bms}600.jsonl` (28 sets each, all ok), grid-mae's `real_grid.py` unedited; host factor 1.418 (PySR), 1.623 (BMS).
- odd (16) and autofe (21): same data and check as bl-grid; `exact` equals bl-grid's on all 148 shared rows.
- `expr` is never cut. New and rerun rows have round-trip floats, the others 15 significant digits. Rows that were cut at 400 characters were rerun: 0 differ in exact / status / maxerr.
- Checks: each suite's own. random / fair_term / classic / new_forms: `rand_base.score`; `_log` rows also fail if dropping any feature still passes.
  wide / poisson: `bl_grid.exact`; nguyen: max error < 1% (`exact_strict`: < 1e-6); srbench: `srbench.solved`.

## Read before using the counts
- classic / new_forms `_log`: Lineweaver-Burk (6 per method) and N02 (6 per method) pass only because `rand_base.score` adds an intercept and refits the exponent; the fitted model is c x^a.
- srbench `_log`: `srbench.solved` accepts a model with a huge constant (truth/model rounds to 0). False positives (`exact` = 1, `maxerr` > 0.3), at each noise level:
  boom_log 1, susier_Lp_log 1, susier_pairs_log 1 (strogatz_barmag1), lasso_log 2 (barmag1, bacres2). The rows are left as the check returned them.

## Counts (exact / runs)
```
random boom: 12/102 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
random susier_Lp: 17/102 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.0 s
random susier_pairs: 10/102 timeout 17 oom 0 crash 0 empty 1 nonpos 0 med 2.3 s
random lasso: 0/102 timeout 6 oom 0 crash 0 empty 0 nonpos 0 med 0.2 s
random boom_log: 12/102 timeout 0 oom 0 crash 0 empty 0 nonpos 45 med 0.3 s
random susier_Lp_log: 13/102 timeout 0 oom 0 crash 0 empty 0 nonpos 45 med 1.9 s
random susier_pairs_log: 11/102 timeout 11 oom 0 crash 0 empty 2 nonpos 45 med 2.2 s
random lasso_log: 2/102 timeout 0 oom 0 crash 0 empty 0 nonpos 45 med 0.1 s
fair_term boom: 0/120 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
fair_term susier_Lp: 0/120 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.1 s
fair_term susier_pairs: 3/120 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
fair_term lasso: 3/120 timeout 0 oom 0 crash 0 empty 2 nonpos 0 med 0.1 s
fair_term boom_log: 0/120 timeout 0 oom 0 crash 0 empty 0 nonpos 3 med 0.3 s
fair_term susier_Lp_log: 0/120 timeout 0 oom 0 crash 0 empty 1 nonpos 3 med 2.1 s
fair_term susier_pairs_log: 0/120 timeout 0 oom 0 crash 0 empty 1 nonpos 3 med 2.1 s
fair_term lasso_log: 0/120 timeout 0 oom 0 crash 0 empty 1 nonpos 3 med 0.1 s
classic boom: 0/240 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
classic susier_Lp: 0/240 timeout 0 oom 0 crash 0 empty 9 nonpos 0 med 2.2 s
classic susier_pairs: 6/240 timeout 0 oom 0 crash 0 empty 10 nonpos 0 med 2.2 s
classic lasso: 5/240 timeout 0 oom 0 crash 0 empty 8 nonpos 0 med 0.1 s
classic boom_log: 57/240 timeout 0 oom 0 crash 0 empty 0 nonpos 65 med 0.3 s
classic susier_Lp_log: 57/240 timeout 0 oom 0 crash 0 empty 0 nonpos 65 med 2.1 s
classic susier_pairs_log: 34/240 timeout 0 oom 0 crash 0 empty 0 nonpos 65 med 2.2 s
classic lasso_log: 30/240 timeout 0 oom 0 crash 0 empty 0 nonpos 65 med 0.1 s
new_forms boom: 0/210 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
new_forms susier_Lp: 0/210 timeout 0 oom 0 crash 0 empty 8 nonpos 0 med 2.2 s
new_forms susier_pairs: 4/210 timeout 0 oom 0 crash 0 empty 4 nonpos 0 med 2.3 s
new_forms lasso: 8/210 timeout 0 oom 0 crash 0 empty 4 nonpos 0 med 0.1 s
new_forms boom_log: 12/210 timeout 0 oom 0 crash 0 empty 0 nonpos 97 med 0.3 s
new_forms susier_Lp_log: 12/210 timeout 0 oom 0 crash 0 empty 0 nonpos 97 med 2.2 s
new_forms susier_pairs_log: 12/210 timeout 0 oom 0 crash 0 empty 0 nonpos 97 med 2.3 s
new_forms lasso_log: 10/210 timeout 0 oom 0 crash 0 empty 0 nonpos 97 med 0.1 s
wide boom: 0/108 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
wide susier_Lp: 0/108 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
wide susier_pairs: 6/108 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.3 s
wide lasso: 6/108 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.6 s
wide boom_log: 62/108 timeout 0 oom 0 crash 0 empty 0 nonpos 10 med 0.3 s
wide susier_Lp_log: 62/108 timeout 0 oom 0 crash 0 empty 0 nonpos 10 med 2.2 s
wide susier_pairs_log: 41/108 timeout 0 oom 0 crash 0 empty 0 nonpos 10 med 2.3 s
wide lasso_log: 37/108 timeout 0 oom 0 crash 0 empty 0 nonpos 10 med 0.6 s
nguyen boom: 0/36 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
nguyen susier_Lp: 0/36 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
nguyen susier_pairs: 0/36 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
nguyen lasso: 0/36 timeout 0 oom 0 crash 0 empty 3 nonpos 0 med 0.6 s
nguyen boom_log: 3/36 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 0.3 s
nguyen susier_Lp_log: 3/36 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 2.3 s
nguyen susier_pairs_log: 3/36 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 2.2 s
nguyen lasso_log: 3/36 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 0.7 s
poisson boom: 0/48 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
poisson susier_Lp: 5/48 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.0 s
poisson susier_pairs: 5/48 timeout 0 oom 0 crash 0 empty 1 nonpos 0 med 2.2 s
poisson lasso: 1/48 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.1 s
poisson boom_log: 0/48 timeout 0 oom 0 crash 0 empty 0 nonpos 48 med 0.0 s
poisson susier_Lp_log: 0/48 timeout 0 oom 0 crash 0 empty 0 nonpos 48 med 0.0 s
poisson susier_pairs_log: 0/48 timeout 0 oom 0 crash 0 empty 0 nonpos 48 med 0.0 s
poisson lasso_log: 0/48 timeout 0 oom 0 crash 0 empty 0 nonpos 48 med 0.0 s
srbench0 boom: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
srbench0 susier_Lp: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.0 s
srbench0 susier_pairs: 3/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
srbench0 lasso: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.6 s
srbench0 boom_log: 14/54 timeout 0 oom 0 crash 0 empty 0 nonpos 19 med 0.3 s
srbench0 susier_Lp_log: 14/54 timeout 0 oom 0 crash 0 empty 0 nonpos 19 med 2.0 s
srbench0 susier_pairs_log: 12/54 timeout 0 oom 0 crash 0 empty 0 nonpos 19 med 2.3 s
srbench0 lasso_log: 2/54 timeout 0 oom 0 crash 0 empty 0 nonpos 19 med 0.7 s
srbench1 boom: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
srbench1 susier_Lp: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.2 s
srbench1 susier_pairs: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.3 s
srbench1 lasso: 1/54 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.7 s
srbench1 boom_log: 2/54 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 0.3 s
srbench1 susier_Lp_log: 2/54 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 2.0 s
srbench1 susier_pairs_log: 2/54 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 2.4 s
srbench1 lasso_log: 2/54 timeout 0 oom 0 crash 0 empty 0 nonpos 24 med 0.7 s
linreg boom: 29/60 timeout 0 oom 0 crash 0 empty 1 nonpos 0 med 7.0 s
linreg susier_Lp: 24/60 timeout 2 oom 0 crash 0 empty 2 nonpos 0 med 5.5 s
linreg susier_pairs: 0/60 timeout 20 oom 40 crash 0 empty 0 nonpos 0 med 120.0 s
linreg lasso: 0/60 timeout 10 oom 10 crash 0 empty 9 nonpos 0 med 55.5 s
odd boom: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
odd susier_Lp: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 1.9 s
odd susier_pairs: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.9 s
odd lasso: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.6 s
odd boom_log: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 8 med 0.3 s
odd susier_Lp_log: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 8 med 1.9 s
odd susier_pairs_log: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 8 med 3.0 s
odd lasso_log: 0/16 timeout 0 oom 0 crash 0 empty 0 nonpos 8 med 0.6 s
autofe boom: 3/21 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.3 s
autofe susier_Lp: 3/21 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 1.8 s
autofe susier_pairs: 2/21 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 2.4 s
autofe lasso: 0/21 timeout 0 oom 0 crash 0 empty 0 nonpos 0 med 0.6 s
autofe boom_log: 3/21 timeout 0 oom 0 crash 0 empty 0 nonpos 12 med 0.3 s
autofe susier_Lp_log: 3/21 timeout 0 oom 0 crash 0 empty 0 nonpos 12 med 2.0 s
autofe susier_pairs_log: 2/21 timeout 0 oom 0 crash 0 empty 0 nonpos 12 med 2.0 s
autofe lasso_log: 0/21 timeout 0 oom 0 crash 0 empty 0 nonpos 12 med 0.6 s
```
