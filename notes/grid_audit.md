# Audit of the benchmark grid (branch grid-audit)

Audited: v2 = graph_eml.py at 7f6ec0d against every package row on the grid branches, bl-grid, bl-ref, srbench and `figures/unified_recovery_cells.jsonl`.
Remote state of 2026-12-22, about 05:45 UTC; several cells were still filling. No stored result was changed. Holdout branches and seeds >= 900,000 were not touched.
Scripts: `audit/` (usage in each file). "Exact" = the stored recovery verdict.

## Verdict
**The grid does not support "v2 is best" yet.**
- v2 is behind on `fair_term` (47 vs PySR 57 of 120) and `nguyen` (19 vs PySR 31, from an older run at 30 s, and BMS 29, of 36), and behind Operon on `odd` at an equal 120 s.
- v2 is ahead on `new_forms` (163 vs PySR 147 of 210) and `random` (40 vs PySR 31 and BMS 31 of 102 at 120 s). PySR's 147 comes from a host 1.62 times slower than the reference, without correction.
- All Operon cells, and the PySR / Operon / SISSO++ classic columns, ran with settings that lower them. They need reruns before anyone compares.
- The package scorers, where they are wrong, are mostly too lenient towards the other packages, not towards v2.

## Problems
"Direction" = what fixing it does to the comparison.

| suite | package | problem | rows affected | direction |
|---|---|---|---|---|
| all | Operon | pyoperon selects by MDL with noise sd = 1 (never passed), so it returns underfitted formulas | every Operon row | against v2, large (see 5) |
| fair_term, new_forms (rerun) | Operon | the first fix, pyoperon's BIC, counts constants only and overfits; no better than the default | every BIC row | against v2 |
| classic, wide, single, ode, autofe, odd | Operon | 500,000 evaluations stop it after 3-20 s, not 60 s; no sin/cos | 412 (classic 240, bl-grid 172) | against v2 |
| classic, wide, ode, single | PySR | no sin/cos, so it cannot write laws that contain them | classic 30 (0/30, v2 30/30); wide 6; ode 1 | against v2 |
| classic, wide, ode, single | SISSO++ | no sin/cos in the operator list | as PySR | against v2 |
| nguyen, new_forms | SISSO++ | wrapper asks SIS for more features than exist when x < 0, so it aborts | 24 (nguyen1-6: 18, N13: 6) | against v2, probably small |
| odd | v2 | 4 of its 15 recoveries need more than 120 s | 4 | against v2: 15 -> 11 of 16; Operon 14, BMS 11, PySR 11 |
| autofe | v2 | 2 of its 18 recoveries need more than 120 s | 2 | against v2: 18 -> 16 of 21; PySR 10 |
| random | v2 | 2 of its 42 recoveries need more than 120 s | 2 | against v2: 42 -> 40 |
| nguyen, odd, autofe (first versions of the others) | all but v2 | v2's cap and seconds were divided by a host factor (3.3-3.7); others got raw wall time. Factors for the other hosts are now measured: 1.5-2.2 | all rows marked `_raw120`, and fair_term / random PySR and BMS | against v2 |
| linreg | boom, susieR, SuSiE, spike-slab | counted exact although the true product was missed; v2 is failed for that | 20 each for boom, susieR (L = p/10), SuSiE; spike-slab 11, susieR (L = 10) 5 | for v2; without interactions boom 29/30 = v2 29/30 |
| random, new_forms, fair_term | all but v2 | `rand_base.score` accepts a junk constant or factor that refits to 0; v2's check rejects it | random at 120 s: PySR 7, BMS 1; at 60 s PySR 7, Operon 2; new_forms: gplearn 5, BMS 2, PySR 1 | for v2 |
| classic | all but v2 | `consts_err` / `refit_sympy` have no junk test at all | SISSO++ 26 of 79 stored exact rows (10 rows are duplicates), SISSO port 21 of 73, Operon 5 of 97, autofeat 2 of 24 | for v2 |
| wide, autofe, odd, ode, poisson | all but v2 | `bl_grid.exact` merges `+c` and `-c`; one constant then looks unused and a true formula is rejected | 1 found (autofe, SISSO++) | negligible |
| poisson | BMS | the scorer does not give a free scale and intercept, which v2's form always has. BMS ties them (2.5 x1 + 2.5 for 3 x1 + 2) | 7 (5 -> 12 of 48 under v2's rule) | against v2 (18/48), still ahead |
| srbench | all | the heatmap cell mixes budgets (120-1800 s), noise levels and duplicates, and drops simplify timeouts from the denominator | whole suite | see 6; both directions |
| linreg | BMS | 20 rows marked crash were killed (rc -9) at 115-144 s: out of memory, not a failed search | 20 | label only |
| classic, wide (heatmap) | v2 | uses the told noise family; the grid uses the domain rule | classic 212 vs 209, wide 95 vs 96 | negligible |

## 1. Same data: passed
SHA-256 of X and y (and the check points and noiseless f where a loader exposes them) for **every** case, not a sample: identical to v2's in every runner loader tested, on new_forms, fair_term, random, classic, wide, autofe, odd, linreg, poisson and nguyen. Not checked: srbench, single, ode, and the PySR and BMS loaders for linreg and classic.

## 2. Scorer
Eight laws, each written as a sympy formula.

| fed to the scorer | rand_base.score | classic (consts_err) | bl_grid.exact | v2 check |
|---|---|---|---|---|
| truth, constants off by 1e-9 / 1e-2, or + constant | 24/24 pass | 24/24 pass | 24/24 pass | 8/8 pass (structure) |
| + tiny extra term | 8/8 rejected | **0/8 rejected** | 8/8 rejected | 7/7 rejected |
| x (1 + tiny junk) | **0/8 rejected** | **0/8 rejected** | 8/8 rejected | 7/8 rejected |
| wrong exponent | 8/8 rejected | 8/8 rejected | 8/8 rejected | not run |

- The one v2 case that passed is (x + c)/(x + k), the same function as the truth, so it is correct.
- v2 does **not** face the same rule as the others. Its rule is stricter on junk, and more generous only in always having a free scale and intercept (`rand_base.score` gives others that too; the classic scorer and `bl_grid.exact` do not).
- 4,231 stored formulas went through one common rule. 259 of them were cut off in storage and could not be judged; all 259 are rejected rows. Rows added later (PySR and BMS on random and new_forms, fair_term) were re-scored separately.

## 3. Rejected rows with a tiny maxerr
`audit/rejected_small_maxerr.txt`: all rejected grid and rand_base rows with maxerr < 1e-4.
`audit/common_rule_report.txt` lists every row whose stored verdict disagrees with the common rule. Nearly all are the truth plus an extra term whose coefficient refits to 0 (SINDy, autofeat, SISSO++, lasso): correctly rejected by v2's rule. What is left:
- 1 real false negative (the +c / -c bug).
- 7 BMS Poisson rows and 3 PySR classic rows (Henderson-Hasselbalch, a fixed factor 1/2 where the truth has 0.434) that pass only with a free scale.
- Limits such as c x^0.0002 - c for ln x (5 BMS new_forms rows and a few Operon rows). They match to about 1e-8 but are not the true form; v2's coefficient bound rejects these too.

## 4. Budget and memory

| | time | memory cap |
|---|---|---|
| v2 | 300 s (times a host factor in the newer rows) | 4.5 GB address space |
| PySR, BMS | 120 s | none (PySR used 0.9 GB and starts under 4.5 GB; BMS at p = 1000 needs over 13 GB) |
| Operon, gplearn | 120 s (gplearn stops at about 7 s; older Operon rows at 3-20 s) | none |
| SISSO++, SINDy, autofeat | 120 s | 3.5 GB |
| boom, susieR, lasso | 120 s | 3.5 GB, fit only |

- One rule of 120 s and 4.5 GB: v2 loses 2 on random, 4 on odd, 2 on autofe, 0 on fair_term, new_forms and nguyen. On the older stored v2 runs it would lose 3 on classic and 1 on wide.
- The memory cap costs v2 little: 7 of its 18 unfinished random rows were rerun with 11 GB. One finished near the limit (seed 149, exact, 160 s on this slower host, 4.5 GB), one needed 383 s, five did not finish in 210 s. PySR solves 3 of the 18 at 120 s.

## 5. Settings
- **Operon.** 31 sampled dev cases (16 classic, 12 new_forms, 3 fair_term), 30 s, sin/cos on. Exact by selection rule: default 9, pyoperon BIC 7, N log mse + length log N 21, MDL with the noise sd estimated from its own best fit 20, truth on the front 24. On the 16 classic cases: default 3, length rule 12. An earlier fair_term sample of 12: default 1, estimated sd 5. The estimated-sd rule used a second fit. These rules were compared with the truth known, so freeze one before the rerun.
  **Decision (coordinator): headline = pyoperon's own MDL at the noise sd estimated from the best front member; side columns: length rule and front_exact.** `operon_pick.py` applies it to a finished regressor or to a stored front. With objectives r2 and length the sd does not enter the search or the optimizer (source, and identical fronts in 14 of 14 fits with a fixed evaluation count), so BIC runs can be re-picked without refitting. On the stored fronts of grid-trig-operon (120 s, sin/cos): odd 16/16 (BIC 3), above v2's 15/16; autofe 8/8 rows so far (BIC 1).
- **PySR.** Its default "best" pick misses a truth that is on its front in 22 of 102 random rows (31 picked, 53 on the front), 7 of 210 on new_forms and 3 of 120 on fair_term. Ten failed classic rows rerun with sin/cos at 120 s: 3 became exact, two of them laws with sin.
- **Equal courtesy for v2.** Of 14 sampled misses, the truth was among v2's 20 best scored structures in 4 (fair_term 2/6, random 2/8). So front counts must not be set against v2's single pick.
- **gplearn.** Run for 110 s instead of 7 s: 0 of 8 sampled failures recovered. Default settings otherwise; its low count is not caused by the early stop.
- **SINDy, autofeat, linear packages.** Their feature lists cannot express most of these laws. Low counts there say nothing about search.
- **What only v2 is told.** The noise family (normal, lognormal or Poisson). It matters on random (20 Poisson and 13 lognormal rows of 102), poisson, wide "rel" and autofe. The other packages minimise squared error, except PySR on the old poisson cell. On classic, new_forms, fair_term and nguyen the noise is normal, so v2 gains nothing.

## 6. Counts
Recomputed from raw rows (`audit_counts.py`). No duplicate rows and no wrong denominators in the grid files. Sign tests are over runs; seeds of one law are not independent, so real p-values are larger.

| suite | v2 at 120 s | best other package | only v2 / only other |
|---|---|---|---|
| new_forms (210) | 163 | PySR 147 | 37 / 21, p = .05 |
| fair_term (120) | 47 | **PySR 57**, BMS 44 | 9 / 19, p = .09 |
| random (102) | 40 | PySR 31, BMS 31 | 16 / 7, p = .09; 19 / 10, p = .14 |
| nguyen (36) | 19 | **PySR 31**, BMS 29 | BMS 5 / 15, p = .04 |

With junk constants rejected for everyone, random becomes v2 40, BMS about 29, PySR about 24.

linreg on the 30 rows without an interaction: v2 29, boom 29, susieR (L = p/10) 26. With an interaction v2 has 22 of 30; packages given only x cannot express the product.

srbench, 54 problems, seed 0, strict solution, timeouts counted as unsolved, 120 s:

| noise | v2 (fbadc8b) | BMS | Operon | gplearn |
|---|---|---|---|---|
| 0 | 19 | 19 | 14 | 6 |
| 0.01 | 7 | **17** | 7 | 5 |

PySR has only 20 problems, at 600 s: 14 solved, BMS 10, Operon 9; v2 has rows for 13 of them and solves 5.

## 7. Reruns
99 stored rows were rerun with the runners' own code (5 per package and suite where the suite was fast, 4 for v2 on random, 2 for BMS on fair_term and random, 1 for susieR on random). **Every verdict matched.** Formulas matched exactly for v2, SINDy, SISSO++, gplearn, susieR and lasso; BMS, PySR, autofeat and BoomSpikeSlab sometimes returned a different formula with the same verdict. Not rerun: Operon, and PySR on random and new_forms.

## Before any claim
1. Rerun Operon everywhere with sin/cos and the full budget; pick with `operon_pick.py`.
2. Rerun PySR and SISSO++ on classic, wide, single and ode with sin/cos; fix the SISSO++ wrapper.
3. Use one scorer for every package and suite: v2's rule (free scale and intercept, no constant without effect).
4. Report v2 at 120 s, with the same host correction for everyone.
5. Split linreg by interaction and srbench by noise and budget.
