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
| linreg | BMS | the 20 p = 1000 rows are marked out of memory and were not run: one such fit was killed above 13.8 GB. They count as not solved in the 51:0; on the 40 rows BMS did run, combined has 36 right and BMS 0 | 20 | label only, the lead holds without them |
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

## What stays open in the 120 s grid (22 December, 19:35 UTC): 3 of 156 columns
| column | why | can it change a verdict of `combined`? |
|---|---|---|
| SINDy, classic | first run (branch main), never rerun; 2 of 240 equations cut | no: ahead (197:0) with the 2 counted for or against SINDy |
| gplearn, srbench0 and srbench1 | constants stored with 3 decimals; the newer files are 600 s runs and do not replace it | very unlikely: ahead 27:1 and 22:0 |

BMS on SRBench is closed (grid-bms-a bb53a96, 120 reference seconds, factor 1.36 before, 1.49 after): 25 / official 20 clean, 22 / 18 at 1% noise (before: 23 / 19, 21 / 17). Against `combined` by our grade: clean ahead (9:1, p .021), 1% now LEVEL (8:2, p .11; was "ahead" 8:1); official: clean ahead (11:0), 1% level (3:10, p .09). final1 by our grade: ahead on both (11:0, 15:1); official: clean ahead (15:0), 1% level (5:10, p .30).
Squared error against the new BMS rows (grid-mae 3a95772): two leads fall to level in extrapolation: final1 on clean (-0.034 [-0.080, +0.001]; was ahead) and `combined` at 1% noise (-0.086 [-0.182, +0.009]; was ahead). final1 stays ahead in range on clean (-0.022) and in extrapolation at 1% (-0.132); in range at 1% it is level.
autofeat on classic is closed (47224ce): the 40 cut equations were rerun, 200 rows carried over from the first run; 22 right, `combined` ahead 192:1.

## BMS: lost sign of a squared negated term, checked on the whole grid (23 December)
The new-law test found one BMS equation whose sign our adapter had read differently from BMS itself. The same adapters produced the grid, so all 1,257 BMS equations of the grid (120 s and 600 s) were checked against their training data (audit/bms_sign.py): flipping any single sign never halves the training error, while the known faulty row is found at once. **No grid row has the fault.** Side find: in one row (random, rand_rand, seed 163) this audit applied the correction z! = gamma(z + 1) a second time; fixed, the row stays not right.

A second session checked independently, also with BMS's own raw text and R2, with the same result: no lost sign. It found two rows with other reading faults, both against BMS, neither right in any reading (synthesis b70d517, results/bms_reader_corrections.jsonl): linreg p250 seed 3 (abs(x209) stored as x209; squared error in range .812 -> .762, extrapolation 1 -> .713 after the cap) and, at 600 s, SRBench feynman_I_50_26 (a constant of 4.9e-1015 is 0 in double precision; in range 1 -> .300). Not applied in the tables: the first moves BMS's linreg mean by .001 in range and .005 in extrapolation, against a lead of .70; the second by .013 on 54 problems.

## Before any claim
1. Rerun Operon everywhere with sin/cos and the full budget; pick with `operon_pick.py`.
2. Rerun PySR and SISSO++ on classic, wide, single and ode with sin/cos; fix the SISSO++ wrapper.
3. Use one scorer for every package and suite: v2's rule (free scale and intercept, no constant without effect).
4. Report v2 at 120 s, with the same host correction for everyone.
5. Split linreg by interaction and srbench by noise and budget.

---
# Addendum: one rule for every method (`results/audit_cells.jsonl`)
Requested by the coordinating session after the first version. Rule and code: `audit/audit_cells.py`. It judges the fitted formula itself, the same way for every package and v2. **These counts replace the stored ones above.**

- All constants are refit to the noiseless f, with a free intercept and one scale per term. *Match* = max relative error < 1e-6, with no term above 1000 max|f|.
- **strict** = match, no junk constant or term, and the *fitted* formula was already the truth up to estimation error: every constant moves by at most 5%, or the fit's squared distance to f is at most 10 times what the number of constants explains. This rejects c S^-0.32 for 0.25/S + 0.5.
- **lenient** = match only. Junk may refit to 0 and constants may move any distance, for v2 too.
- nguyen uses the same rule; `close_fit` keeps the old count (error under 1%). linreg: the full truth, product included, for both columns.
- The per-additive-term limit on random is gone from both rules; strict already rejects extra terms.

| suite (n) | v2 strict / lenient, no time limit | **v2 strict at 120 s (compare this one)** | PySR | BMS | Operon | next best |
|---|---|---|---|---|---|---|
| new_forms (210) | 162 / 168 | 162 | 139 / 147 | partial (194): 118 / 121 | partial (115): 85 / 90 | SISSO++ 37 / 76 |
| fair_term (120) | 47 / 47 | 47 | 57 / 57 | 43 / 45 | 54 / 59 | SISSO++ 16 / 24 |
| random (102) | 42 / 42 | 40 | 24 / 35 | 29 / 33 | none yet | susieR 17 / 18 |
| nguyen (36) | 10 / 10 | 10 | 22 / 25 | 12 / 12 | 11 / 13 | SISSO++ 3 / 3 |
| odd (16) | 15 / 15 | 11 | 9 / 9 | 11 / 11 | 16 / 16 | gplearn 4 / 4 |
| autofe (21) | 18 / 18 | 16 | 13 / 16 | 10 / 10 | 13 / 18 | SISSO++ 2 / 15 |
| poisson (48) | 19 / 19 | 19 | 0 / 5 | 11 / 12 | 17 / 18 | susieR 5 / 6 |
| wide (108) | 96 / 97 | 96 | 75 / 90 | 84 / 88 | none yet | log-linear susieR / boom 62 / 62 |
| classic (240) | 209 / 213 | 209 | partial (156): 134 / 134 | partial (98): 70 / 72 | partial (8): 8 / 8 | log-linear susieR / boom 48 / 57 |

- **nguyen: PySR leads clearly.** Strict 22 with its default pick, 25 with the length rule; BMS 12, Operon 11 (lenient 13), v2 10.
- **fair_term: v2 is third.** PySR 57, Operon 54, v2 47.
- **nguyen changes most.** Of v2's 19 stored successes 10 are the true formula, of BMS's 29 only 12. SINDy has 33 close fits and no true formula. The statement above that v2 trails clearly on nguyen holds for close fits, not for recovery.
- **v2 also had one false success:** N15 at 5% noise, seed 1, carries an extra 0.0005 cos(x1) that v2's own check accepts.
- **The 10x limit matters for PySR on new_forms.** 7 rows (N07, N13, N35) have the right structure but dropped a scale constant, so the fitted curve is 13-19 times further from f than estimation error allows. With a looser limit (20x) PySR has 146. v2 always fits a scale, so it cannot fail this way.
- `lenient_unknown` counts rows whose formula was cut off in storage. SINDy, autofeat and lasso have many, so their lenient counts are lower bounds.
- v2 rows for new_forms, fair_term and random store only the structure; its constants were refit to the training data first.
- srbench is not in the file: it uses its own criterion and is still being rerun.

linreg, exact truth:

| | v2 | boom | susieR (L = p/10) | susieR + products | SuSiE port + products | Operon |
|---|---|---|---|---|---|---|
| no interaction | 29/30 | 29/30 | 26/30 | 5/20 | 10/19 | 12/30 |
| interaction | 22/30 | 0/30, cannot express it | 0/30, cannot express it | 5/20 | 9/15 | 6/30 |

Lasso with products (new rows): 0/30 and 0/30. SISSO++ 0/60 is 60 timeouts, not a search result.

## Random by family (17 draws each, strict/lenient)
| method | law | sparse_lin | lin_odd | mult_log | periodic | rational | sum |
|---|---|---|---|---|---|---|---|
| v2 | 8/8 | 15/15 | 0/0 | 9/9 | 9/9 | 1/1 | 42/42 |
| bms | 5/6 | 10/11 | 0/0 | 13/15 | 0/0 | 1/1 | 29/33 |
| pysr | 4/7 | 9/10 | 1/1 | 7/12 | 3/5 | 0/0 | 24/35 |
| susier_Lp | 0/0 | 16/17 | 0/0 | 1/1 | 0/0 | 0/0 | 17/18 |
| susier_Lp_log | 1/1 | 0/2 | 0/0 | 12/14 | 0/0 | 0/0 | 13/17 |
| boom | 0/0 | 12/16 | 0/0 | 0/1 | 0/0 | 0/0 | 12/17 |
| boom_log | 1/1 | 0/2 | 0/0 | 11/14 | 0/0 | 0/0 | 12/17 |
| gplearn | 0/2 | 0/3 | 0/0 | 2/3 | 0/0 | 0/0 | 2/8 |
| sissopp | 0/6 | 1/6 | 1/1 | 0/3 | 0/0 | 0/0 | 2/16 |

v2 at 120 s: 7 / 15 / 0 / 8 / 9 / 1 = 40. SINDy, autofeat and lasso have no strict success.
- **v2's lead over BMS on random comes from the periodic family** (9 against 0; the BMS rows are real misses, 3-71% off, all at the time limit). On the other five together v2 has 31 at 120 s and BMS 29, and BMS ran on a 1.69x slower host without correction.
- BMS leads on mult_log, susieR (linear) on sparse_lin. lin_odd and rational: at most 1 of 17 for any method.
- With 17 draws per family, differences of 1-3 mean nothing.

## Does v2's lead survive a better pick for PySR?
Operon's default pick was replaced by a better one; PySR's was not. `front` = truth anywhere on PySR's front: an upper bound, and a looser check than strict.

| suite | PySR default pick | PySR front | v2 at 120 s |
|---|---|---|---|
| new_forms (210) | 139 | 154 | 162 |
| fair_term (120) | 57 | 60 | 47 |
| random (102) | 24 | 53 | 40 |
| odd (16) | 9 | 16 | 11 |
| autofe (21) | 13 | 19 | 16 |
| poisson (48) | 0 | 16 | 19 |

- **Rule, fixed before any grid front was seen** (`pysr_pick.py`): N log(mse) + complexity log(N), PySR's own complexity, nothing tuned. It becomes the method `pysr_pick`, beside the default pick `pysr`. "v2 is ahead of PySR" is claimed only where v2 beats both. The column stays empty until rows with fronts exist.
- v2 leads on new_forms and poisson even against a perfect pick.
- **random, odd and autofe are open** until PySR's fronts are stored and picked by a data-only rule. The stored PySR rows have no fronts, so they need reruns.

## Operon on autofe
Strict 13, lenient 18. All 5 differences carry junk; no closeness limit makes them pass. gravity (3): spurious sin/cos/exp pieces, and also outside the limit. single-exp (2): 1.12 exp(-x1 + cos(0.11 x5)) and the same with exp(-0.009 x2) for 3 exp(-x1); inside the limit, but they contain an input that the truth does not. The length rule does not rescue any of the 5. Front: 21 of 21. Winner: v2 at 120 s has 16 under both rules, Operon 13 strict and 18 lenient.

## Partial columns, same cases only
| suite | package | cases | package strict | v2 at 120 s on the same cases | package front |
|---|---|---|---|---|---|
| classic | pysr | 156 | 134 | 142 | 137 |
| classic | operon | 8 | 8 | 8 | 8 |
| classic | bms | 98 | 70 | 89 | - |
| new_forms | operon | 115 | 85 | 91 | 100 |
| new_forms | bms | 194 | 118 | 146 | - |

## PySR, second pick (`pysr_pick`)
Only rows with a stored front; where a suite is incomplete they are not a random sample.

| suite | method | rows | default pick | length rule | front | v2 at 120 s |
|---|---|---|---|---|---|---|
| autofe | pysr | 21 of 21 | 13 | 15 | 19 | 16 |
| classic | pysr | 240 of 240 | 175 | 186 | 187 | 209 |
| fair_term | pysr | 120 of 120 | 58 | 60 | 60 | 47 |
| linreg | pysr | 60 of 60 | 15 | 24 | 0 | 51 |
| new_forms | pysr | 210 of 210 | 140 | 154 | 156 | 162 |
| nguyen | pysr | 36 of 36 | 22 | 25 | 33 | 10 |
| odd | pysr | 16 of 16 | 9 | 15 | 15 | 11 |
| poisson | pysr | 48 of 48 | 0 | 7 | 16 | 19 |
| poisson | pysr_poisson | 48 of 48 | 0 | 8 | 17 | 19 |
| random | pysr_600 | 102 of 102 | 23 | 30 | 54 | 40 |
| random | pysr | 102 of 102 | 25 | 31 | 55 | 40 |
| srbench0 | pysr | 54 of 54 | 37 | 36 | 0 | 18 |
| srbench1 | pysr_600 | 54 of 54 | 31 | 31 | 0 | 21 |
| srbench1 | pysr | 54 of 54 | 30 | 31 | 0 | 21 |
| wide | pysr | 108 of 108 | 75 | 70 | 93 | 96 |

- The length rule is not always better: on wide it loses 2 rows that the default gets right. So "already exact, no front" must not be counted as exact for `pysr_pick`.
- PySR's stored loss is Float32. Long members such as sin(4.5e10 / x^2) fit its rounding errors, and their loss is not reproducible in exact arithmetic. `pysr_pick` therefore recomputes the mse in double precision; on the squared-loss rows checked (81 in classic, nguyen and wide) this changes no pick.

**Storage loss in the Operon files.** Constants are printed with 17 fixed decimals, so a tiny one (1e-18 in front of exp(41)) is cut to 0 or a few digits. Such front members cannot be scored and are skipped (`front_unscored`): 2 members in 1 of the stored rows so far, and that row is still strict. New runs should print with %.17g.

## Files and refresh
`results/audit_rows.jsonl`: every judged row (linreg and srbench not included). `audit_cells.py refresh` fetches, judges only new or changed rows and rewrites both files. It takes a rescaled file once complete, the `_raw120` one until then.

## Grades: right, nearly right, right form
Three disjoint columns, the same code for every method (`audit/audit_cells.py`, `audit/truths.py`). In the older sections above, strict = right, lenient = right + right form + some of nearly.
- **right:** the strict rule.
- **nearly:** not right, but RMS error below 1% of the truth's sd on both the in-range and the extrapolation points, with at most 2x the truth's nodes.
- **right_form:** right form, badly fitted or with junk. Never added to the other two.
- **History, to be stated wherever the grades are used:** at first the lenient rule also counted as nearly. After seeing 12 random cases the coordinator removed it: 0.62 x^2 + 1.7 against 2.48 x^0.84 had passed, and 297 of 627 such rows were more than 10% off. The change was made after seeing outcomes. It lowers the rivals more than v2 (autofe: Operon 13 right and 5 right form).
- The truth is each suite's own function called on symbols; all 372 distinct truths reproduce the held-out values to 1e-9. One node count for truth and model.
- Constants that are numerically zero (removing them changes the values by less than 1e-6) are dropped first, for every method.

Right / nearly / right form; v2 and v2_new at 120 s:

| suite (n) | v2 | v2_new | combined | pysr | pysr_pick | operon | bms | sissopp | gplearn |
|---|---|---|---|---|---|---|---|---|---|
| new_forms (210) | 162 / 4 / 4 | 161 / 5 / 4 | 166 / 4 / 1 | 140 / 0 / 8 | 154 / 1 / 1 | 165 / 2 / 6 | 140 / 2 / 4 | 88 / 1 / 10 | 23 / 0 / 14 |
| fair_term (120) | 47 / 2 / 0 | 47 / 2 / 0 | 66 / 0 / 0 | 58 / 0 / 0 | 60 / 1 / 0 | 54 / 1 / 5 | 45 / 0 / 1 | 12 / 0 / 4 | 0 / 0 / 0 |
| random (102) | 40 / 0 / 0 | 50 / 0 / 1 | 54 / 0 / 0 | 25 / 0 / 13 | 31 / 0 / 9 | 25 / 3 / 17 | 32 / 0 / 2 | 18 / 0 / 2 | 2 / 0 / 5 |
| nguyen (36) | 10 / 0 / 0 | 10 / 0 / 0 | 12 / 0 / 0 | 22 / 0 / 3 | 25 / 0 / 0 | 11 / 2 / 2 | 12 / 0 / 0 | 6 / 0 / 0 | 7 / 0 / 0 |
| odd (16) | 11 / 0 / 0 | 15 / 0 / 0 | 15 / 0 / 0 | 9 / 0 / 0 | 15 / 0 / 0 | 16 / 0 / 0 | 11 / 0 / 0 | 6 / 0 / 5 | 4 / 0 / 0 |
| autofe (21) | 16 / 0 / 0 | 18 / 0 / 0 | 18 / 0 / 0 | 13 / 0 / 3 | 15 / 0 / 3 | 13 / 0 / 5 | 10 / 0 / 2 | 13 / 0 / 0 | 0 / 0 / 2 |
| poisson (48) | 19 / 0 / 0 | 19 / 0 / 0 | 20 / 0 / 0 | 0 / 0 / 5 | 7 / 0 / 0 | 17 / 0 / 1 | 10 / 0 / 1 | 2 / 0 / 3 | 0 / 0 / 1 |
| wide (108) | 96 / 0 / 1 | 96 / 0 / 1 | 101 / 0 / 0 | 75 / 3 / 13 | 70 / 4 / 20 | 56 / 1 / 30 | 85 / 0 / 7 | 53 / 4 / 3 | 50 / 0 / 1 |
| classic (240) | 209 / 2 / 4 | 209 / 2 / 4 | 213 / 3 / 4 | 175 / 0 / 2 | 186 / 0 / 0 | 186 / 3 / 6 | 167 / 5 / 3 | 81 / 0 / 3 | 24 / 0 / 12 |

SRBench, 54 problems, seed 0 (`_600` = 600 s, the others 120 s):

| method | clean: right / nearly / right form | official | 1% noise: right / nearly / right form | official |
|---|---|---|---|---|
| combined_600 | 33 / 4 / 0 | 31 | none yet | - |
| v2_600 | 33 / 4 / 0 | 33 | none yet | - |
| v2_new_600 | none yet | - | 31 / 3 / 1 | 10 |
| pysr_600 | 40 / 5 / 1 | 39 | 31 / 3 / 0 | 27 |
| pysr_600_pick | none yet | - | 31 / 6 / 0 | - |
| operon_600 | 41 / 3 / 0 | 20 | 41 / 6 / 0 | 9 |
| bms_600 | 29 / 4 / 2 | 20 | 28 / 4 / 1 | 22 |
| pysr | 37 / 5 / 0 | 36 | 30 / 3 / 0 | 26 |
| pysr_pick | 36 / 5 / 0 | 36 | 31 / 5 / 0 | 26 |
| v2 | 18 / 2 / 0 | 19 | 21 / 1 / 0 | 7 |
| operon | 40 / 3 / 0 | 20 | 40 / 6 / 0 | 9 |
| bms | 25 / 4 / 0 | 20 | 22 / 2 / 0 | 18 |
| sissopp | 20 / 1 / 0 | - | 15 / 0 / 4 | - |
| gplearn | 7 / 0 / 0 | 6 | 6 / 0 / 0 | 5 |

- The official check rounds constants to 3 decimals and so rejects correct answers: BMS's 0.0795775 x1/(x2 x3) for x1/(4 pi x2 x3) fails. It rejects 11 (clean) and 15 (1% noise) right answers of Operon, 0 and 14 of v2 at 120 s. It also accepts two wrong ones.
- Best method per suite and 12 random nearly rows: `audit/nearly_report.txt`.

**v2_new** = the always-answering version. Its own grid runs are used first, then the 31 reruns of v2's runs without an answer, and v2 rows are copied where nothing else exists yet (`copied` counts them).
- The 65 copied rows that took 55-120 s, where the budget could have cost answers, were rerun with the budget: 37 right before, 37 after, none lost. The remaining copies took under 55 s.
- One loss is known: random 50019 was right in v2 without a time limit (228 s).
- It may use 8 GB; the other packages ran under 3.5 to 4.5 GB.

**Incomplete columns that could change a row:** none.


## SRBench, 1% noise, 600 s (history: version 0de6748, not `combined`)
`v2_new_600` in the tables. Same rows and noise draw as the packages (loader code is the same).
- Our grade: 31 of 54 right, 3 nearly; PySR 31 with either pick (7:7), BMS 28 (7:4, p 0.55): level. Official: 10 against PySR 27 (1:18, p 0.0001) and BMS 22 (1:13, p 0.002): BEHIND both. Reason as at 120 s: leftover constants and exponents near an integer. All three columns complete, PySR with the 6 reruns. Operon with fronts and the fair pick: 41 right, the most of all (2:12, p 0.013, BEHIND); official 9 (4:3, level).
- **Official check: 10 for ours (9 without the false pass on feynman_test_1, see above), 27 for PySR.** The check allows one free constant, added or multiplied, and wants the rest right to 3 decimals. In at least 14 of our 22 right but officially failed answers there is a small intercept besides the coefficient, so `6.292*x1/(x2*x3) - 0.006` fails where PySR's `6.284*x1/(x2*x3)` passes. Paired: 1:18, p < 0.001; against BMS 1:13, p 0.002. That is a real difference in the answer, so show the official count next to ours.
- Not equal time: ours had 600 reference seconds (1600-1800 s on its slow host); the packages had 600 s on a host whose speed was not measured.

## SRBench, clean, 600 s: `combined`
- Our grade: 33 of 54 right, 4 nearly; PySR 40 (5:12, p 0.14, level), Operon 41 with the declared pick (4:12, p 0.077, level) and BMS 29 (9:5, p 0.424, level). Official: 31 against PySR 39 (3:11, p 0.057, level, just); counting only official passes that are also right by our grade, on both sides: 30 against 37 (4:11, p 0.12, level). That drops our feynman_test_1 and PySR's feynman_II_27_16 and strogatz_shearflow1, which carry small extra terms, BMS 20 (14:3, p 0.013, ahead), Operon 20 (13:2, p 0.007, ahead). PySR has the most right answers. PySR includes the 13 reruns: feynman_I_6_2b is not solved; strogatz_barmag1 found another equation and is now wrong (41 -> 40). BMS includes the repeated strogatz_shearflow1, which it solves. The old v2 had 33 as well (2:2).
- Official check: 31, PySR 39 (3:11, p 0.057), BMS 20, Operon 14. **One of our 31 is a fault of the check** (feynman_test_1): it rounds 1/149551 to 0 and takes 0 for a constant ratio, although our formula is `exp(-16.2 sqrt(x7) + 4.46 x7)` where the truth has `1/sin(x7/2)^4`. So 30 is the honest count. The same false pass on this problem is in v2_600 (33, so 32) and in v2_new_600 at 1% noise (10, so 9); BMS at 1% has one too (feynman_III_10_19). The tables keep the stored official counts. Three rows go the other way: the same function as the truth, written differently.
- Time: ours used at most 92% of 600 reference seconds; the speed of the packages' host was not measured.

## SRBench: rows lost in the check
`solved()` in srbench.py blocks for ever if its sympy process dies; the model is then lost and the row says "hard timeout" (found by the gplearn runner). A fit that runs over says "budget exceeded" instead. Suspect rows at 600 s: PySR clean feynman_I_6_2b, PySR 1% strogatz_bacres1 and feynman_test_20, BMS clean strogatz_shearflow1; none of ours. They count as "unknown" in the leads until they are rerun. **If PySR has I_6_2b right, `combined` is behind PySR on the clean level (3:12, p 0.035) instead of level (4:12, p 0.077).**

**Second fault, same place (found by a PySR runner).** SIGTERM is blocked in the children of a Julia process, so a timed-out sympy check survives `terminate()`. The parent then hangs at exit until the outer limit, which loses the model ("hard timeout"), and the stray child takes CPU from the fits beside it.
- Can only happen where PySR runs through srbench.py. The PySR runs of the ten suites (new_forms, linreg, random, fair_term, classic, wide, odd, autofe, nguyen, poisson) check inside the worker, without a child process, and have no timeout or crash row: not affected. BMS and Operon do not load Julia, so their check children die as intended.
- 600 s, clean: one stray from feynman_I_6_2b on. Beside it ran the 12 rows finished after it (strogatz_barmag1 to vdp2; 10 of them solved, barmag1 and shearflow2 not), possibly also the two before it.
- 600 s, 1%: strays from strogatz_bacres1 and feynman_test_20, the last two rows. About the last 4 rows before them (II_35_21, II_6_15b, I_10_7, I_12_11) may have shared the CPU.
- 120 s: at 1% the runner dropped its 6 affected rows itself; the clean level has no timed-out check so far.

## SRBench: wall seconds against reference seconds
Host speed of the srbench runner: factor 1.49 (warm) to 2.08 (cold cache), measured once, after all runs, on the host of the later rows; the earlier rows ran on another host that was never measured (`srb_host.jsonl`). 600 wall seconds there are about 288-403 reference seconds.

| rows | budget | effective reference seconds |
|---|---|---|
| ours, v2_600 (v2b) | 600 wall | same host and rule as the early rivals; not measured |
| ours, combined_600 clean (d0c08b9) | reference (.92 x 600 x 1.37 raw) | up to 552 |
| ours, 0de6748, 1% | reference (factor 2.68-3.05) | up to 600 |
| ours, f258d6a, 1% | reference (factor 1.6) | up to 554 |
| PySR clean, BMS / PySR / Operon 1%, Operon clean with fronts | 600 wall | about 288-403 (first PySR waves: other host, not measured) |
| BMS clean | 600 wall | not measured |
| **BMS at 120 s, both levels** | **120 wall** | not measured; about 58-81 if that host was as slow |
| Operon, PySR, `combined` at 120 s | reference | 120 |

**Ours had more effective time (about 1.4-1.9 times) in every 600 s comparison of combined_600, 0de6748 and f258d6a with a rival.** Bound: count one of our runs only if it had ended within 288 or 403 reference seconds, all others as not solved (too strict, since the search would have answered at the shorter limit).

| ours | rival | grade | as run | within 403 s | within 288 s |
|---|---|---|---|---|---|
| combined, clean | PySR | strict | 33 v 40, p .14, level | 32 v 40, p .10, level | 29 v 40, p .027, BEHIND |
| combined, clean | PySR | official | 31 v 39, p .057, level | 29 v 39, p .021, BEHIND | 27 v 39, p .008, BEHIND |
| combined, clean | BMS | strict | 33 v 29, level | 32 v 29, level | 29 v 29, level |
| combined, clean | BMS | official | 31 v 20, p .013, ahead | 29 v 20, p .049, ahead | 27 v 20, p .14, level |
| 0de6748 and f258d6a, 1% | all | both | | no verdict changes | no verdict changes |

At 120 s the two "ahead of BMS" by strict grade (12:2 and 8:1) are not safe: against BMS with 600 wall seconds `combined` at 120 reference seconds is level (33 v 29, 28 v 28), and at 1% officially behind (11 v 22, p .007). Both BMS cells were rerun at 120 reference seconds on 22 December, 19:30 UTC: clean stays ahead (9:1, p .021), 1% is level (8:2, p .11).
Random at 600 s: all five files (PySR 2, Operon 2, BMS 1) used 600 reference seconds, budget_raw / host_factor = 599-600 on every row.

## SRBench at 600 s: finished table
54 problems, one seed. strict / official. Our row is final1 (6aac3e1, column `eq`), 600 WALL seconds on the rivals' host, so the times are now alike (factor stored per row: 1.38 for 43 rows, 1.84 for 65; BMS clean and the first PySR waves ran on an earlier, unmeasured host).

| method | clean | 1% noise |
|---|---|---|
| **final1** | **38 / 36** | **35 / 13** |
| Operon, declared pick | 41 / 20 | 41 / 9 |
| Operon, default pick | 27 / 14 | 22 / 7 |
| PySR, default pick | 40 / 39 | 31 / 27 |
| pysr_pick | no fronts stored | 31 / not run |
| BMS | 29 / 20 | 28 / 22 |

final1 against (strict; official): clean: PySR 5:7 level; 4:7 level. Operon declared pick 3:6 level; 17:1 ahead, default pick 14:3 ahead; 22:0 ahead. BMS 12:3 ahead (p .035); 18:2 ahead. 1%: PySR 10:6 level; 2:16 BEHIND (p .001). Operon declared pick 2:8 level (p .11); 6:2 level, default 15:2 ahead; 8:2 level. BMS 11:4 level; 2:11 BEHIND (p .023). "Ahead of Operon" (both picks): only official, clean. Full table: audit/srb600.txt.
History, with 1.4-1.9 times the rivals' effective time: combined 33 / 31 clean; 0de6748 31 / 10 and f258d6a 36 / 14 at 1%; v2_600 33 / 33 clean (rivals' time).
The truth is on Operon's front 41 times on each level and the declared pick finds it every time. Operon's default pick was recomputed with its own evaluator at noise sd 1; on the 108 rows at 120 s, where it is stored, the recomputed pick is the same every time.
SRBench's misses were studied during development. Side number `eq_ic` (with the intercept test): clean 38 / 36, 1% 36 / 22; official at 1% level with PySR (2:7, p .18) and BMS (4:4), ahead of both Operon picks (14:1, 16:1). The frozen version has this test on, but is other code (a331ec8e) and was not run here. `eq` graded again from the raw rows: same verdict on all 108.

## SRBench: overlap with the 40 tuning laws
5 of 54 problems have the form of one of them: feynman_III_7_38, II_13_23, I_10_7, I_12_5, I_34_27. Right on the other 49, clean, 600 s: `combined` 30, PySR 35 (5:10), BMS 25 (9:4), Operon 24 (12:6). 1% noise: v2_new_600 28, PySR 28 (7:7), BMS 25 (7:4).

## Random at 600 s
`audit/random600.txt` (refreshed with every cycle): PySR, Operon and BMS at 600 reference seconds against `combined` at 120 s on the same draws, by family. The unit is the draw. Complete: every rival covers all 102 draws. Operon final: 23 against 54 (35:4), the truth on its front 60 times. PySR final: default 23, pysr_pick 30, `combined` 54 (33:2 and 27:3). Without mult_log and periodic, the two families with the largest gaps, 17:2 and 12:3. v2 was never run at 600 s on this suite; its column had up to 300 s.

## SRBench at 120 s: combined (d0c08b9)
54 problems per level, one seed, unit = problem. Wins:losses are combined's.

| level | grade | combined | PySR default | pysr_pick | BMS |
|---|---|---|---|---|---|
| clean | strict | 33 | 37 (5:9, p .42, level) | 36 (6:9, p .61, level) | 23 (12:2, p .013, ahead) |
| clean | official | 31 | 36 (4:9, p .27, level) | 36 (5:10, p .30, level) | 19 (13:1, p .002, ahead) |
| 1% | strict | 28 | 30 (5:7, p .77, level) | 31 (5:8, p .58, level) | 21 (8:1, p .039, ahead) |
| 1% | official | 11 | 26 (1:16, p .0003, BEHIND) | 26 (1:16, p .0003, BEHIND) | 17 (3:9, p .15, level) |

- **Operon, rerun with fronts and the fair pick (`grid_operon_srbench`, 54 + 54): the most right answers of all methods on both levels, 40 clean and 40 at 1%.** Combined against it, strict: clean 33 against 40 (5:12, p .14, level), 1% 28 against 40 (2:14, p .004, BEHIND). Official: clean 31 against 20 (13:2, p .007, ahead), 1% 11 against 9 (5:3, p .73, level). Operon against PySR default: strict 5:2 (level) and 11:1 (p .006, ahead); official 0:16 and 0:17 (behind).
- The old Operon runs (25 and 22) had the default pick, no front, and no raised limit on generations. The official check was run here on our pick, which differs from the runner's pick in 59 of 108 rows (runner's pick: 14 and 7). The truth is on the front in 40 and 40 rows and our pick finds it every time; the 40 equations at 1% were read one by one. Seven checks gave no verdict and count as unsolved.
- Errors against Operon (combined minus Operon): clean in range BEHIND (+0.0013 [0.0003, 0.0026], both tiny), clean extrapolation level (+0.056 [-0.018, 0.134]), 1% level on both (+0.0009 and +0.050 [-0.006, 0.112]). The runner's own official check of the fair pick (57812a3) agrees with the 20 and 9 on every row.
- Operon keeps small leftover constants and imprecise constants as combined does; hence its low official count.
- Official = the run-time `solved` count, because the rivals' official counts are run-time counts too; a cleaned count (33 / 9) exists for combined only.
- The verdict at 1% depends on the grade. 19 combined rows are right and not official: they keep a small leftover constant (-0.011) or exponents such as 1.0007, which our strict grade accepts after a refit and the official check rejects. PySR has 4 such rows. The equations as printed are not the exact law.
- No sympy verdict: 3 clean and 6 rows at 1%, counted unsolved; all nine are wrong by the strict grade as well.
- Official passes that are not the law: clean feynman_test_1, feynman_test_20; 1% feynman_test_1, feynman_I_50_26. Without them combined has 29 and 9.
- Without the five problems whose laws were used for tuning, all strict verdicts stay the same.
- 600 s does not help combined on clean data: 33 at both times.
- Errors (capped relative MSE, difference combined minus rival, 95% interval). Against PySR default: in range level on both levels; extrapolation clean BEHIND (+0.065 [0.006, 0.138]), 1% level (+0.022 [-0.035, 0.088]). Against pysr_pick: level on all four. Against BMS: ahead in range on both levels and in extrapolation at 1%; clean extrapolation level.

## Frozen test of the regression move (f258d6a against 39e780c, seeds 770,000-773,019)
Scripts `audit/frozen_check.py` (datasets rebuilt, every stored structure refitted here), `audit/frozen_report.py`, tables `audit/frozen_report.txt`. Unit = draw, 200 pairs.
- Reported counts and means reproduce exactly from the rows: right 82 -> 90 (+12 -4), MSE .180 -> .132 and .230 -> .188.
- Errors are confirmed: my refit gives .173 -> .130 in range (43 draws better, 11 worse, p 1e-5) and .226 -> .187 beyond (42:13, p 1e-4). 95% intervals from the stored rows: -15% to -38% and -3% to -32%.
- **The gain in right equations is borderline, not established**: +12 -4 is p 0.077; my strict grade gives 81 -> 90, +13 -4, p 0.049. Five single grades differ between the two.
- By group: p >= 100 and nested sums carry the error result (11:0 and 12:0 draws in range). Classic laws do not gain: +0 -3 right (mine +0 -2), 10:8 draws in range, extrapolation unchanged.
- Order of commits: freeze f258d6a 11:32; shards first pushed 12:02, 12:10, 12:17 and 12:56, each marked unread or without a result; report 13:00. All 400 rows are identical to their first push, and no search or model code changed after the freeze. Commits cannot show that nobody looked at a file.
- Marks ("MSE down 5%, right not down by more than 2"): marks sent by message at 08:55 and 10:57 UTC, first committed with the result at 13:00. The message times are as given by the coordinating session; this audit has not read those transcripts, and the repository alone does not show it. The report script is also first committed at 13:00. Later frozen tests will have their marks committed before the run. The groups and seeds were written down at 08:58, before any run.
- The rows hold no constants and cut the structure at 400 characters (9 of 400, none counted right); so the errors can be checked by refit only.
- One base draw (771017) crashed and counts as error 1; without it the result is the same.
- SRBench 1% noise, 600 s: strict 36, official 14 (`results/audit_frozen_srb.jsonl`). Strict: PySR 31 (9:4, p 0.27), BMS 28 (11:3, p 0.057), the plain version 31 (8:3, p 0.23): level. Official: PySR 27 (2:15, p 0.002, BEHIND), BMS 22 (3:11, p 0.057, level, just), plain version 10 (5:1, level). Added later: Operon with the fair pick has 41 right (2:7, p 0.18, level) and 9 official (7:2, p 0.18, level); so f258d6a does not have the highest strict count.

## linreg: what "right" means there
The linreg count is support only, for every method: exactly the true inputs and the true product. Two stricter readings (`audit/linreg_near.py`, `audit/linreg_near.txt`, `audit/linreg_ties.py`, `results/audit_linreg_ties.jsonl`):

| method (of 60) | support, as in the grid | grade of the other suites (constants near) | separate coefficients |
|---|---|---|---|
| combined, v2 | 51 | 51 | 51 |
| boom | 29 | 29 | 29 |
| susieR (L = p/10) | 26 | 24, 2 without equation | 26 |
| pysr_pick | 24 | 23 | 6 |
| Operon | 18 | 18 | 18 |
| PySR default | 15 | 4 | 0 |
| SISSO++ | 14 | 9 | 0 |
| autofeat | 2 | 2 | 2 |

- Separate coefficients: every number in the raw equation is refitted to the noiseless truth; an input printed without a number keeps coefficient 1. sympy expands `1.44*(x27 + x31)` into two terms, so the grade of the other suites does not see ties; it rejects them only when the shared value is not near the truth. Ties can therefore pass on every suite, not only here.
- **Decision (coordinating session): the declared grade stays.** linreg "right" = right variables for every method, labelled as such: it was fixed beforehand and is the reading more generous to the rivals. "Constants near the truth" is the side number (combined 51 / 51, pysr_pick 24 / 23, Operon 18 / 18, SISSO++ 14 / 9, PySR default 15 / 4). No cell changes.
- By separate coefficients Operon passes pysr_pick; first place is the same in every reading.
- SISSO++ on random is being rerun with the size-based rung; its earlier complete file (13 of 102) stays until then and is marked old.

## Operon: declared pick and its own default pick
The declared pick takes the noise sd from the best front member. That member overfits when inputs are many and rows few (N = 50, p >= 50: the estimate is about 0.4 of the true sd on linreg), and the pick then takes too long an equation. Side row `operon_default`: Operon's own choice (MDL at noise sd 1) from the same stored fronts, same grade, 120 s. **"Ahead of Operon" must hold against both picks, otherwise "level".** Right answers; brackets: wins:losses of `combined`.

| suite | combined | declared pick | default pick | verdict in the table |
|---|---|---|---|---|
| classic | 213 | 186 (35:8, p 0.028, ahead) | 96 (120:3, p 0, ahead) | ahead |
| wide | 101 | 56 (45:0, p 3e-05, ahead) | 62 **better pick here** (39:0, p 0.0039, ahead) | ahead |
| autofe | 18 | 13 (6:1, p 0.5, level) | 4 (14:0, p 0.062, level) | level |
| odd | 15 | 16 (0:1, p 1, level) | 15 (1:1, p 1, level) | level |
| poisson | 20 | 17 (7:4, p 0.66, level) | 7 (16:3, p 0.12, level) | level |
| nguyen | 12 | 11 (2:1, p 1, level) | 0 (12:0, p 0.062, level) | level |
| new_forms | 166 | 165 (25:24, p 1, level) | 121 (61:16, p 0.029, ahead) | level |
| fair_term | 66 | 54 (18:6, p 0.11, level) | 13 (53:0, p 0, ahead) | level |
| random | 54 | 25 (33:4, p 0, ahead) | 26 **better pick here** (30:2, p 0, ahead) | ahead |
| linreg | 51 | 18 (34:1, p 0, ahead) | 23 **better pick here** (29:1, p 0, ahead) | ahead |
| srbench0 | 33 | 40 (5:12, p 0.14, level) | 26 (13:6, p 0.17, level) | level |
| srbench1 | 28 | 40 (2:14, p 0.0042, behind) | 22 (11:5, p 0.21, level) | behind |

The default pick is better on wide, random and linreg (on linreg's 20 rows with N = 50: 5 against 0), worse or much worse elsewhere. No suite verdict of `combined` changes, in right answers or in errors; two subgroups of random do (sparse_lin, and p >= 50 with N = 50): ahead of the declared pick only, so "level". The rule covers right answers and both errors.

## Rule for the next column, fixed before its run
Decided by the coordinating session, committed here before the first row exists:

> OUR COLUMN = the equation WITHOUT the intercept test: that is the settled default, and the owner hasn't approved the optional intercept. The one with the test is a side number on every suite. The only thing that can swap them is an explicit yes from the owner before the first grid row is read by anyone; after that the column is fixed whatever the numbers say.

Fields: `eq`, `eq.exact`, `eq.solved` (our column) and `eq_ic`, `eq_ic.exact`, `eq_ic.solved` (side number). Seeds >= 900,000 stay off limits, with one recorded exception given by the coordinating session: grading the new rows of the suite breadth on 960,000-960,095.

**Code of the run final1**: CODE b4f682a (search-additive), driver 77a2a7f. Compared with core-poly's fresh test, `results/fresh_sha256.txt` at 7b32dc4 (16:12:22 UTC, before that test ran according to its commit message; `root/` is the patched checkout, the branch's own infer.py is not used):

| file | sha256 in b4f682a | in the fresh test |
|---|---|---|
| infer.py | 444f82f69e2af4a0a6cb7b51de1e40282e7c07ef5d315b198f1144fceec36343 | root/: the same |
| model.py | 0f9bc5a4b23652e2adcbf5511125ff42b0bd527b67f91777c5e75e88b8877b19 | root/: the same |
| graph_eml.py | 9deecc6118885a7ab1400403c8d54197f5f6da04a48e0fa5b8a4098da3cbd738 | not listed for root/; the same in new/ |
| bench_unified.py | b00276befb92819887538661b0c2f894ddc910b30e077adb1d764ae1a824150d | not listed for root/; the same in new/ |

**Changed at 16:48 UTC, before any complete file existed: CODE = 6aac3e1**, not b4f682a. The runner of the grid withdrew b4f682a because its one change, the root fix of the search (6 lines of infer.py), failed its mark in core-poly's fresh test, a test apart from this grid (search-additive 04790b7, 16:47). Rows of b4f682a are set aside and not graded; `newgrid.py` refuses them. Confirmed by the coordinating session (CODE 6aac3e15d517665fb1baa1193ddfa55e011bfed6): the reason is the fresh core_poly test alone, by a rule set before it ran; the hold before that came from the merge checks (2 of 20 frozen draws worse), not from grid rows. Hosts 2-6 had already started with b4f682a because a GO crossed with the hold. The coordinating session on those rows: "I haven't read any row of it, and no host has reported a result from it to me; I can't vouch for more than that." They stay aside, unread, until the grid is graded. The runner tried `newgrid.py` on 8 smoke rows (one job each, before the grid). 6aac3e1: infer.py 12d7ec68f1c3a4013584d7e7bf63aec501ea46b2666d2af89a8affdca46b3577; model.py, graph_eml.py, bench_unified.py as in the table above. The rule for our column does not change.

## New column final1 (6aac3e1, search-additive 7450fb9), 120 s
1,321 of 1,321 rows, one code version, no duplicates; 1,319 ok. Our column is `eq`, without the intercept test, as fixed before the run. Verdicts are for final1 against each method (right answers, paired by law). Full numbers: audit/newgrid.txt.

| suite | final1 | combined | PySR | pysr_pick | Operon | Operon default | BMS | SISSO++ |
|---|---|---|---|---|---|---|---|---|
| autofe | **18** of 21 | 18 level | 13 level | 15 level | 13 level | 4 level | 10 level | 13 level |
| classic | **212** of 240 | 213 level | 175 ahead | 186 ahead | 186 ahead | 96 ahead | 167 ahead | 81 ahead |
| fair_term | **68** of 120 | 66 level | 58 level | 60 level | 54 level | 13 ahead | 45 ahead | 12 ahead |
| linreg | **53** of 60 | 51 level | 15 ahead | 24 ahead | 18 ahead | 23 ahead | 0 ahead | 14 ahead |
| new_forms | **171** of 210 | 166 level | 140 level | 154 level | 165 level | 121 ahead | 140 level | 88 ahead |
| nguyen | **13** of 36 | 12 level | 22 level | 25 level | 11 level | 0 level | 12 level | 6 level |
| odd | **16** of 16 | 15 level | 9 level | 15 level | 16 level | 15 level | 11 level | 6 level |
| poisson | **24** of 48 | 20 level | 0 ahead | 7 ahead | 17 level | 7 ahead | 10 ahead | 2 ahead |
| random | **60** of 102 | 54 level | 25 ahead | 31 ahead | 25 ahead | 26 ahead | 32 ahead | 18 ahead |
| srbench0 | **36** of 54 | 33 level | 37 level | 36 level | 40 level | 26 ahead | 25 ahead | 20 ahead |
| srbench1 | **36** of 54 | 28 ahead | 30 level | 31 level | 40 level | 22 ahead | 22 ahead | 15 ahead |
| wide | **101** of 108 | 101 level | 75 ahead | 70 ahead | 56 ahead | 62 ahead | 85 ahead | 53 ahead |

breadth (96 rows, the recorded exception):

| arm | rival | ours | rival | wins:losses | p | verdict |
|---|---|---|---|---|---|---|
| ours | v2 | 71 | 72 | 6:7 | 1 | level |
| ours | pysr | 71 | 56 | 20:5 | 0.022 | ahead |
| ours | pysr_pick | 71 | 57 | 19:5 | 0.032 | ahead |
| ours | operon | 71 | 54 | 23:6 | 0.023 | ahead |
| ours | operon_default | 71 | 41 | 36:6 | 0.00052 | ahead |
| ours | bms | 71 | 58 | 19:6 | 0.046 | ahead |

- **Against `combined`:** better only on srbench1 (36 v 28, 9:1, p .021); level on all other suites. One of 12 tests at p = .021 would not survive a correction for 12 tests.
- **SRBench is not unseen:** the problems that Operon had right and `combined` had not were diagnosed one by one before this version (branch speed, notes/speed.md 9e, from this audit's lists). The misses of `combined` on the whole grid were open to the developers. Only the test on new laws can confirm a gain.
- **SRBench official check:** clean 35 (PySR 36, level); 1% noise 13, BEHIND PySR and pysr_pick (26; 2:15, p .002).
- **Side number, with the intercept test (`eq_ic`):** same right answers except srbench1 37 and nguyen 12. Official at 1% 23 against 13, level with PySR (3:6, p .51). Not our column.
- Failures: wide I.6.2 seed 1 (SVD did not converge in the search); srbench1 feynman_I_50_26 (timeout in the driver's side test after the fit had ended; graded as a failure as agreed; at most +1). Two N28 rows over 121 s count as not solved; both are wrong anyway.
- Limit guard: 51 right answers looked at, 0 right only in a limit.
- The runner's own `exact` is not used: on nguyen it accepts 8 approximations that this grade rejects.
- bigp and core are not graded here.

### Errors of final1 (grid-mae 1d1cb6b, capped relative MSE, 95% bootstrap by law)
Full tables: audit/newgrid_errors.txt (newgrid_errors.py final1); sensitivity: newgrid_errors_side.py final1.
- Against `combined`: level in all 24 comparisons.
- BEHIND PySR, pysr_pick and Operon in extrapolation on clean SRBench (+0.082, +0.058, +0.073): mostly 4 to 5 problems with error 1 (I_50_26, I_30_3, shearflow1, barmag1, test_20). `combined` was level there with pysr_pick and Operon.
- BEHIND in range by small amounts: nguyen against PySR, pysr_pick, Operon (+0.0004); clean SRBench against Operon (+0.002); new_forms against Operon (+0.010, almost all from the two late rows; still behind without them); wide against BMS (+0.009, one crash; level without it).
- Four failed or late rows (error 1 by the rule fixed for `combined`) decide several verdicts: with them the leads of `combined` in range on wide over PySR, pysr_pick, Operon and SISSO++ become level. Without them they are ahead again; that is a side number that favours us, not the result.

| real, 28 sets | combined | PySR | pysr_pick | Operon | Operon default | BMS | SISSO++ |
|---|---|---|---|---|---|---|---|
| in | -0.0091 [-0.052, +0.03] level | -0.1 [-0.16, -0.048] ahead | -0.06 [-0.11, -0.013] ahead | -0.016 [-0.046, +0.019] level | -0.14 [-0.24, -0.065] ahead | -0.072 [-0.11, -0.037] ahead | -0.11 [-0.19, -0.035] ahead |
| ex | +0.086 [-0.029, +0.21] level | +0.051 [-0.044, +0.16] level | +0.085 [-0.009, +0.19] level | +0.032 [-0.03, +0.1] level | -0.033 [-0.15, +0.084] level | +0.035 [-0.093, +0.17] level | +0.018 [-0.11, +0.15] level |

## Three-arm test (branch synthesis, A merged, B all-inputs state, C + size prior)
`audit/three_arm_check.py`: 344 draws, 1294 rows, none failed. Every error was computed again from the stored trees and constants on rebuilt data: identical. Marks evaluated from the committed text:
- B fails mark 3 only: near, error in range +4.07% (limit +2%); beyond -2.71%. One draw of 48 causes it (764040, 0.0018 -> 0.0024). Mark 2 passes exactly at its limit (right -1).
- C fails marks 3 (+14.7% in range, +34.1% beyond), 4 (+5.5%), 5 (+8.6%) and 6 (right -2, limit -1; its error is 65% lower). Mark 3 comes from 2 draws of 48.
- Order: marks 1-5 committed 13:31 and 13:36, mark 6 with its group 13:48 (bdb6d0b), arm C replaced 14:00 with the marks unchanged; first start 15:06, discarded after a crash; first rows pushed 15:23. The seven files equal their first complete push. Commits cannot show that nobody read a row early.
- After the start one script fault was repaired (91a5f78, 15:15: count data stopped before the fit); those draws were run again. Groups, seeds and marks did not change.

## Grades kept from earlier runs
Grades are stored and reused; three rows (Operon, random, 600 s) had kept a grade from a faulty first run, one of them wrong. After the fix all 21,236 graded rows were graded again from their sources with the present code (`audit/regrade.py`): no row differs in right, nearly or right form.

## Right only in a limit: side count
The refit in the grader can push a constant to an extreme where another formula turns into the truth: `sin(0.1 x)` with a huge factor becomes `x`, `log(cos(c x))` becomes `x^2`. Found by the runner of branch breadth.
- **The main count has no guard.** The grade was declared final before this was seen, every flip hits a rival, and no conclusion depends on it.
- **Side count, every method alike** (`audit/limit_guard.py`, `limit_only` and `right_guarded` in `audit_cells.jsonl`): a match must exist with every constant within a factor 10 of its stored value and with its sign. Our versions: 0 rows fail. Rows that could not be checked: 0.
- A first version (the refit that was found moves no constant by more than a factor 10) was dropped: it also failed 15 exact truths in which a scale only wandered between two constants.
- For the 360 new laws the guard is part of the main grade from the start (`notes/new_law_test_plan.md`).

| suite | method | right | right with the guard |
|---|---|---|---|
| classic | operon | 186 | 184 |
| classic | operon_default | 96 | 92 |
| fair_term | operon | 54 | 53 |
| fair_term | operon_default | 13 | 12 |
| new_forms | operon | 165 | 160 |
| nguyen | bms | 12 | 11 |
| poisson | operon_default | 7 | 6 |
| random | bms | 32 | 31 |
| random | gplearn | 2 | 1 |
| random | operon | 25 | 23 |
| random | operon_600 | 23 | 22 |
| random | pysr_pick | 31 | 30 |
| wide | operon | 56 | 54 |
| wide | operon_default | 62 | 60 |

## Is a lead real?
`results/audit_leads.jsonl` (`audit/leads.py`), all rivals. Rule fixed before the first run, the same for every suite and not to be changed: the law is the independent unit, not the seed. Right answers: exact sign-flip test over laws, ahead / behind if p < 0.05. Squared error (capped at 1): 95% bootstrap interval over laws. Otherwise "level"; "unknown" if equations cut in storage could change the verdict.
**Our one column is `combined`, on every suite.** Decided before its classic, wide, new_forms and poisson rows existed; v2 and v2_new are history. A later version replaces it on all suites or on none. fair_term is shown as "tuned on this suite". A fair test is drafted in notes/new_law_test_plan.md.
**`combined` on fair_term is not an independent result.** Its factor screen was designed from v2's misses on these 40 laws and selected on noise seed 0; seeds 1 and 2 are the same laws, and some of their misses had been inspected too (notes/search_additive.md on search-additive). `tuned_on` marks these rows. Its gain on fresh random draws was 6 against 1 in the author's own test, p = 0.125. A fair test needs new laws with a linear term, run once by all methods.
**Other suites share those laws** (`tuned_overlap`): classic all 40, wide 10 of 18, new_forms 2 of 40 (same form up to constants and input order; the linear term is absent there). On wide the 8 laws outside the 40 give: combined 48 of 48, BMS 42 (6:0), PySR default 38 (10:0), PySR second pick 35 (13:0); only the last is ahead by the rule (8 laws). v2_new also has 48 there, so the factor screen adds nothing on them; its 7 gains and 2 losses on wide are all on the shared laws.
Limits: with about 60 comparisons a few verdicts are chance. autofe (7 laws), odd and poisson (8) are marked `few_laws`: the bootstrap interval is too narrow there, and a sign-flip test on 5 laws or fewer that differ can never reach p < 0.05. Columns with an old setup are included and marked (`setup`).

| suite | ours | rival | right (wins:losses) | squared error in range | squared error, extrapolation |
|---|---|---|---|---|---|
| autofe | combined | bms | level (8:0, p 0.12) | ahead (-0.00089 [-0.0025, -3.5e-05]) | ahead (-0.01 [-0.027, -0.00055]) |
| autofe | combined | operon | level (6:1, p 0.5) | ahead (-0.0027 [-0.0081, -5e-06]) | level (-0.0022 [-0.0052, 0.00027]) |
| autofe | combined | pysr | level (5:0, p 0.25) | ahead (-0.00067 [-0.0012, -0.00021]) | ahead (-0.0084 [-0.017, -0.0012]) |
| autofe | combined | pysr_pick | level (3:0, p 1) | level (-0.00098 [-0.003, 1.2e-05]) | level (-0.0055 [-0.017, 0.00071]) |
| autofe | combined | sissopp | level (5:0, p 0.5) | ahead (-7.5e-05 [-0.00019, -4e-06]) | level (-0.0023 [-0.0069, 0.00025]) |
| autofe | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (-4e-06 [-1.1e-05, 0]) |
| autofe | v2_new | bms | level (8:0, p 0.12) | ahead (-0.00089 [-0.0025, -3.6e-05]) | ahead (-0.01 [-0.027, -0.00054]) |
| autofe | v2_new | operon | level (6:1, p 0.5) | ahead (-0.0027 [-0.0081, -5e-06]) | level (-0.0022 [-0.0052, 0.00027]) |
| autofe | v2_new | pysr | level (5:0, p 0.25) | ahead (-0.00067 [-0.0012, -0.00021]) | ahead (-0.0084 [-0.016, -0.0012]) |
| autofe | v2_new | pysr_pick | level (3:0, p 1) | level (-0.00098 [-0.003, 1.2e-05]) | level (-0.0055 [-0.017, 0.0007]) |
| autofe | v2_new | sissopp | level (5:0, p 0.5) | ahead (-7.5e-05 [-0.00019, -4e-06]) | level (-0.0023 [-0.0068, 0.00016]) |
| classic | combined | bms | ahead (54:8, p 0.0013) | ahead (-0.0096 [-0.024, -9.4e-05]) | ahead (-0.024 [-0.054, -0.0019]) |
| classic | combined | operon | ahead (35:8, p 0.028) | ahead (-3.9e-05 [-7e-05, -1.3e-05]) | ahead (-0.018 [-0.042, -0.0023]) |
| classic | combined | pysr | ahead (42:4, p 0.00076) | ahead (-0.00095 [-0.0018, -0.00036]) | ahead (-0.033 [-0.075, -0.0045]) |
| classic | combined | pysr_pick | ahead (31:4, p 0.0059) | ahead (-0.0042 [-0.013, -3e-06]) | ahead (-0.023 [-0.058, -5.8e-05]) |
| classic | combined | sissopp | ahead (135:3, p 0) | ahead (-0.0096 [-0.023, -0.0016]) | ahead (-0.19 [-0.29, -0.091]) |
| classic | combined | v2_new | level (6:2, p 0.62) | ahead (-0.0042 [-0.013, -5e-06]) | ahead (-0.0061 [-0.017, -1.4e-05]) |
| classic | v2_new | bms | ahead (52:10, p 0.0027) | level (-0.0054 [-0.021, 0.0082]) | level (-0.018 [-0.049, 0.0069]) |
| classic | v2_new | operon | level (33:10, p 0.058) | level (0.0041 [-4.9e-05, 0.012]) | level (-0.012 [-0.028, 0.00027]) |
| classic | v2_new | pysr | ahead (40:6, p 0.0022) | level (0.0032 [-0.0015, 0.012]) | ahead (-0.027 [-0.061, -0.0025]) |
| classic | v2_new | pysr_pick | ahead (29:6, p 0.02) | level (-4.1e-05 [-0.013, 0.012]) | level (-0.017 [-0.045, 0.0029]) |
| classic | v2_new | sissopp | ahead (131:3, p 0) | level (-0.0054 [-0.022, 0.0084]) | ahead (-0.18 [-0.29, -0.086]) |
| fair_term | combined | bms | ahead (26:5, p 0.012) | ahead (-0.0058 [-0.014, -0.00029]) | ahead (-0.055 [-0.11, -0.012]) |
| fair_term | combined | operon | level (18:6, p 0.11) | level (1e-06 [-0.00024, 0.00025]) | level (-0.0064 [-0.022, 0.0039]) |
| fair_term | combined | pysr | level (13:5, p 0.21) | ahead (-0.014 [-0.034, -0.0015]) | ahead (-0.053 [-0.1, -0.016]) |
| fair_term | combined | pysr_pick | level (13:7, p 0.4) | ahead (-0.0032 [-0.0092, -9.7e-05]) | ahead (-0.033 [-0.066, -0.0089]) |
| fair_term | combined | sissopp | ahead (55:1, p 0) | ahead (-0.0055 [-0.01, -0.0017]) | ahead (-0.12 [-0.22, -0.036]) |
| fair_term | combined | v2_new | ahead (19:0, p 0.00049) | level (-0.00023 [-0.00078, 0.00013]) | ahead (-0.036 [-0.087, -0.00096]) |
| fair_term | v2_new | bms | level (16:14, p 0.89) | ahead (-0.0055 [-0.013, -0.00032]) | level (-0.019 [-0.063, 0.017]) |
| fair_term | v2_new | operon | level (7:14, p 0.35) | level (0.00023 [-0.00012, 0.00074]) | level (0.03 [-0.011, 0.084]) |
| fair_term | v2_new | pysr | level (8:19, p 0.18) | ahead (-0.014 [-0.034, -0.0014]) | level (-0.017 [-0.077, 0.043]) |
| fair_term | v2_new | pysr_pick | level (8:21, p 0.12) | ahead (-0.003 [-0.0084, -9.3e-05]) | level (0.0032 [-0.042, 0.053]) |
| fair_term | v2_new | sissopp | ahead (37:2, p 2e-05) | ahead (-0.0053 [-0.0098, -0.0017]) | ahead (-0.084 [-0.18, -0.0034]) |
| linreg | combined | bms | ahead (51:0, p 0) | ahead (-0.7 [-0.78, -0.62]) | ahead (-0.69 [-0.78, -0.6]) |
| linreg | combined | operon | ahead (34:1, p 0) | ahead (-0.092 [-0.17, -0.01]) | ahead (-0.19 [-0.3, -0.08]) |
| linreg | combined | pysr | ahead (38:2, p 0) | ahead (-0.18 [-0.27, -0.077]) | ahead (-0.23 [-0.35, -0.12]) |
| linreg | combined | pysr_pick | ahead (31:4, p 0) | ahead (-0.13 [-0.21, -0.038]) | ahead (-0.22 [-0.34, -0.11]) |
| linreg | combined | sissopp | ahead (37:0, p 0) | ahead (-0.3 [-0.4, -0.21]) | ahead (-0.43 [-0.54, -0.32]) |
| linreg | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (0 [0, 0]) |
| linreg | v2_new | bms | ahead (51:0, p 0) | - | - |
| linreg | v2_new | operon | ahead (34:1, p 0) | - | - |
| linreg | v2_new | pysr | ahead (38:2, p 0) | - | - |
| linreg | v2_new | pysr_pick | ahead (31:4, p 0) | - | - |
| linreg | v2_new | sissopp | ahead (37:0, p 0) | - | - |
| new_forms | combined | bms | level (46:20, p 0.14) | ahead (-0.0075 [-0.016, -0.0013]) | level (-0.049 [-0.13, 0.033]) |
| new_forms | combined | operon | level (25:24, p 1) | level (0.0002 [-1.1e-05, 0.00056]) | level (0.021 [-0.018, 0.087]) |
| new_forms | combined | pysr | level (46:20, p 0.14) | level (-0.00034 [-0.00075, 0.0001]) | level (-0.013 [-0.094, 0.075]) |
| new_forms | combined | pysr_pick | level (34:22, p 0.48) | level (-0.005 [-0.015, 0.00035]) | level (-0.0077 [-0.079, 0.077]) |
| new_forms | combined | sissopp | ahead (79:1, p 6e-05) | ahead (-0.014 [-0.024, -0.0051]) | ahead (-0.22 [-0.35, -0.11]) |
| new_forms | combined | v2_new | level (9:4, p 0.5) | level (-5.6e-05 [-0.00017, 1.4e-05]) | level (0.0053 [-0.011, 0.028]) |
| new_forms | v2_new | bms | level (40:19, p 0.17) | ahead (-0.0074 [-0.016, -0.0012]) | level (-0.054 [-0.13, 0.012]) |
| new_forms | v2_new | operon | level (23:27, p 0.83) | behind (0.00026 [2e-06, 0.00072]) | level (0.016 [-0.015, 0.062]) |
| new_forms | v2_new | pysr | level (42:21, p 0.18) | level (-0.00028 [-0.00075, 0.00026]) | level (-0.018 [-0.092, 0.048]) |
| new_forms | v2_new | pysr_pick | level (31:24, p 0.66) | level (-0.0049 [-0.015, 0.00052]) | level (-0.013 [-0.078, 0.05]) |
| new_forms | v2_new | sissopp | ahead (78:5, p 0.00016) | ahead (-0.014 [-0.024, -0.005]) | ahead (-0.23 [-0.35, -0.12]) |
| nguyen | combined | bms | level (4:4, p 1) | level (-0.00015 [-0.0015, 0.00072]) | level (-0.099 [-0.32, 0.09]) |
| nguyen | combined | operon | level (2:1, p 1) | behind (0.00046 [0.00015, 0.00079]) | level (0.1 [-0.0074, 0.25]) |
| nguyen | combined | pysr | level (3:13, p 0.14) | behind (0.00042 [9e-05, 0.00078]) | level (0.04 [-0.14, 0.26]) |
| nguyen | combined | pysr_pick | behind (1:14, p 0.047) | behind (0.00045 [0.00013, 0.00079]) | level (0.069 [-0.078, 0.27]) |
| nguyen | combined | sissopp | level (7:1, p 0.38) | level (0.00022 [-0.00029, 0.00069]) | level (-0.057 [-0.2, 0.066]) |
| nguyen | combined | v2_new | level (2:0, p 0.5) | level (5e-06 [-2.6e-05, 4.2e-05]) | level (-0.036 [-0.1, 0.00027]) |
| nguyen | v2_new | bms | level (4:6, p 0.75) | level (-0.00015 [-0.0015, 0.0007]) | level (-0.063 [-0.27, 0.11]) |
| nguyen | v2_new | operon | level (1:2, p 1) | behind (0.00045 [0.00016, 0.00077]) | behind (0.14 [0.024, 0.28]) |
| nguyen | v2_new | pysr | level (3:15, p 0.1) | behind (0.00042 [9.8e-05, 0.00076]) | level (0.076 [-0.1, 0.29]) |
| nguyen | v2_new | pysr_pick | behind (1:16, p 0.031) | behind (0.00044 [0.00014, 0.00077]) | level (0.11 [-0.043, 0.31]) |
| nguyen | v2_new | sissopp | level (6:2, p 0.5) | level (0.00022 [-0.00028, 0.00067]) | level (-0.021 [-0.18, 0.12]) |
| odd | combined | bms | level (5:1, p 0.38) | ahead (-0.012 [-0.028, -0.00037]) | ahead (-0.075 [-0.23, -3.3e-05]) |
| odd | combined | operon | level (0:1, p 1) | level (0 [-1e-06, 2e-06]) | level (1.3e-05 [-0, 4e-05]) |
| odd | combined | pysr | level (7:1, p 0.25) | ahead (-0.0021 [-0.0049, -0.00028]) | level (-0.00077 [-0.0018, 4.7e-05]) |
| odd | combined | pysr_pick | level (1:1, p 1) | level (4e-06 [-6.2e-05, 6.2e-05]) | level (-0.00062 [-0.0021, 0.00017]) |
| odd | combined | sissopp | level (9:0, p 0.062) | ahead (-0.00055 [-0.0014, -6.5e-05]) | ahead (-0.022 [-0.067, -2.3e-05]) |
| odd | combined | v2_new | level (0:0, p 1) | level (0 [-0, 0]) | level (-2.3e-05 [-7e-05, 0]) |
| odd | v2_new | bms | level (5:1, p 0.38) | ahead (-0.012 [-0.028, -0.00036]) | level (-0.075 [-0.23, 4.6e-05]) |
| odd | v2_new | operon | level (0:1, p 1) | level (0 [-1e-06, 2e-06]) | level (3.7e-05 [-0, 8.4e-05]) |
| odd | v2_new | pysr | level (7:1, p 0.25) | ahead (-0.0021 [-0.0049, -0.0003]) | level (-0.00075 [-0.0018, 8.9e-05]) |
| odd | v2_new | pysr_pick | level (1:1, p 1) | level (4e-06 [-6.2e-05, 5.6e-05]) | level (-0.0006 [-0.0021, 0.00024]) |
| odd | v2_new | sissopp | level (9:0, p 0.062) | ahead (-0.00055 [-0.0014, -6.4e-05]) | level (-0.022 [-0.067, 1.9e-05]) |
| poisson | combined | bms | level (11:1, p 0.078) | ahead (-0.04 [-0.064, -0.013]) | level (-0.11 [-0.27, 0.057]) |
| poisson | combined | operon | level (7:4, p 0.66) | ahead (-0.047 [-0.073, -0.017]) | level (-0.14 [-0.41, 0.08]) |
| poisson | combined | pysr | ahead (20:0, p 0.016) | ahead (-0.3 [-0.32, -0.27]) | ahead (-0.26 [-0.51, -0.034]) |
| poisson | combined | pysr_pick | ahead (13:0, p 0.016) | level (-0.019 [-0.043, 0.0061]) | level (-0.12 [-0.38, 0.13]) |
| poisson | combined | sissopp | ahead (18:0, p 0.016) | ahead (-0.037 [-0.06, -0.015]) | level (-0.15 [-0.36, 0.036]) |
| poisson | combined | v2_new | level (1:0, p 1) | level (-0.0057 [-0.016, 0]) | level (-0.02 [-0.06, 0]) |
| poisson | v2_new | bms | level (10:1, p 0.12) | ahead (-0.034 [-0.053, -0.011]) | level (-0.091 [-0.27, 0.11]) |
| poisson | v2_new | operon | level (7:5, p 0.84) | ahead (-0.041 [-0.072, -0.001]) | level (-0.12 [-0.41, 0.13]) |
| poisson | v2_new | pysr | ahead (19:0, p 0.031) | ahead (-0.29 [-0.32, -0.26]) | level (-0.24 [-0.5, 0.019]) |
| poisson | v2_new | pysr_pick | ahead (12:0, p 0.031) | level (-0.014 [-0.041, 0.015]) | level (-0.1 [-0.38, 0.18]) |
| poisson | v2_new | sissopp | ahead (17:0, p 0.031) | ahead (-0.031 [-0.059, -0.0025]) | level (-0.13 [-0.36, 0.09]) |
| random | combined | bms | ahead (29:7, p 0.00031) | ahead (-0.049 [-0.075, -0.027]) | ahead (-0.14 [-0.21, -0.068]) |
| random:law | combined | bms | level (4:1, p 0.38) | ahead (-0.01 [-0.019, -0.0029]) | level (-0.026 [-0.19, 0.15]) |
| random:lin_odd | combined | bms | level (3:0, p 0.25) | ahead (-0.14 [-0.22, -0.071]) | ahead (-0.3 [-0.48, -0.13]) |
| random:mult_log | combined | bms | level (3:3, p 1) | level (0.0013 [-0.016, 0.02]) | level (-0.063 [-0.23, 0.069]) |
| random:periodic | combined | bms | ahead (11:0, p 0.00098) | ahead (-0.068 [-0.13, -0.016]) | ahead (-0.4 [-0.58, -0.23]) |
| random:rational | combined | bms | level (2:2, p 1) | ahead (-0.0062 [-0.014, -0.00076]) | level (-0.015 [-0.041, 0.0038]) |
| random:sparse_lin | combined | bms | level (6:1, p 0.12) | ahead (-0.071 [-0.17, -0.0099]) | level (-0.018 [-0.17, 0.15]) |
| random:linear | combined | bms | ahead (9:1, p 0.021) | ahead (-0.11 [-0.17, -0.052]) | ahead (-0.16 [-0.29, -0.036]) |
| random:p>=50 | combined | bms | ahead (17:3, p 0.0026) | ahead (-0.088 [-0.14, -0.047]) | ahead (-0.19 [-0.3, -0.085]) |
| random:p>=50,N=50 | combined | bms | level (3:1, p 0.62) | ahead (-0.14 [-0.33, -0.0032]) | ahead (-0.27 [-0.53, -0.036]) |
| random:p>=50,N=200 | combined | bms | ahead (10:0, p 0.0019) | ahead (-0.077 [-0.13, -0.034]) | ahead (-0.22 [-0.4, -0.068]) |
| random:p>=50,N=1000 | combined | bms | level (4:2, p 0.69) | ahead (-0.072 [-0.13, -0.019]) | level (-0.092 [-0.26, 0.057]) |
| random | combined | operon | ahead (33:4, p 0) | ahead (-0.03 [-0.062, -0.0056]) | level (-0.033 [-0.087, 0.018]) |
| random:law | combined | operon | level (6:1, p 0.12) | ahead (-0.084 [-0.21, -0.0066]) | level (0.029 [-0.044, 0.14]) |
| random:lin_odd | combined | operon | level (1:2, p 1) | level (0.0056 [-0.014, 0.035]) | level (-0.062 [-0.2, 0.023]) |
| random:mult_log | combined | operon | ahead (10:0, p 0.0019) | level (-0.078 [-0.21, 0.0079]) | level (0.014 [-0.16, 0.19]) |
| random:periodic | combined | operon | level (7:1, p 0.07) | level (-0.0056 [-0.013, 0.00023]) | level (-0.05 [-0.21, 0.072]) |
| random:rational | combined | operon | level (2:0, p 0.5) | level (-0.00052 [-0.0015, 0.00018]) | level (-0.0041 [-0.014, 0.0043]) |
| random:sparse_lin | combined | operon | level (7:0, p 0.016) | level (-0.015 [-0.031, -0.0033]) | ahead (-0.12 [-0.27, -0.013]) |
| random:linear | combined | operon | level (8:2, p 0.11) | level (-0.0046 [-0.018, 0.012]) | ahead (-0.093 [-0.19, -0.016]) |
| random:p>=50 | combined | operon | ahead (14:1, p 0.00098) | ahead (-0.037 [-0.092, -0.0024]) | level (-0.046 [-0.14, 0.042]) |
| random:p>=50,N=50 | combined | operon | level (6:0, p 0.031) | level (-0.019 [-0.053, 0.017]) | level (-0.11 [-0.43, 0.22]) |
| random:p>=50,N=200 | combined | operon | ahead (6:0, p 0.031) | ahead (-0.073 [-0.19, -0.0014]) | ahead (-0.078 [-0.2, -0.0029]) |
| random:p>=50,N=1000 | combined | operon | level (2:1, p 1) | level (-0.0024 [-0.0067, 2.4e-05]) | level (0.034 [-2e-05, 0.1]) |
| random | combined | pysr | ahead (32:3, p 0) | ahead (-0.034 [-0.064, -0.011]) | ahead (-0.096 [-0.17, -0.03]) |
| random:law | combined | pysr | level (6:1, p 0.12) | ahead (-0.024 [-0.048, -0.0069]) | level (0.031 [-0.049, 0.16]) |
| random:lin_odd | combined | pysr | level (2:1, p 1) | level (-0.022 [-0.05, 0.01]) | ahead (-0.12 [-0.26, -0.019]) |
| random:mult_log | combined | pysr | ahead (8:0, p 0.0078) | level (-0.065 [-0.19, 0.007]) | level (-0.17 [-0.41, 0.035]) |
| random:periodic | combined | pysr | ahead (7:0, p 0.016) | ahead (-0.011 [-0.02, -0.0043]) | ahead (-0.18 [-0.39, -0.004]) |
| random:rational | combined | pysr | level (2:0, p 0.5) | ahead (-0.008 [-0.016, -0.0014]) | level (-0.056 [-0.14, 0.0014]) |
| random:sparse_lin | combined | pysr | level (7:1, p 0.07) | ahead (-0.071 [-0.19, -0.0074]) | level (-0.076 [-0.25, 0.1]) |
| random:linear | combined | pysr | level (9:2, p 0.065) | ahead (-0.047 [-0.11, -0.0054]) | level (-0.097 [-0.21, 0.0095]) |
| random:p>=50 | combined | pysr | ahead (17:0, p 2e-05) | ahead (-0.065 [-0.13, -0.016]) | ahead (-0.16 [-0.28, -0.06]) |
| random:p>=50,N=50 | combined | pysr | ahead (6:0, p 0.031) | level (-0.12 [-0.34, 0.013]) | ahead (-0.33 [-0.64, -0.0093]) |
| random:p>=50,N=200 | combined | pysr | ahead (9:0, p 0.0039) | ahead (-0.07 [-0.18, -0.01]) | ahead (-0.19 [-0.37, -0.048]) |
| random:p>=50,N=1000 | combined | pysr | level (2:0, p 0.5) | ahead (-0.027 [-0.05, -0.0081]) | level (-0.032 [-0.14, 0.069]) |
| random | combined | pysr_pick | ahead (26:3, p 2e-05) | ahead (-0.011 [-0.02, -0.0029]) | ahead (-0.077 [-0.14, -0.014]) |
| random:law | combined | pysr_pick | level (3:0, p 0.25) | ahead (-0.013 [-0.029, -0.0019]) | level (-0.022 [-0.19, 0.14]) |
| random:lin_odd | combined | pysr_pick | level (1:2, p 1) | level (0.0032 [-0.004, 0.014]) | level (-0.058 [-0.19, 0.023]) |
| random:mult_log | combined | pysr_pick | ahead (9:0, p 0.0039) | level (-0.031 [-0.082, 0.0062]) | level (-0.11 [-0.29, 0.044]) |
| random:periodic | combined | pysr_pick | level (5:0, p 0.062) | ahead (-0.0077 [-0.016, -0.00027]) | ahead (-0.26 [-0.47, -0.064]) |
| random:rational | combined | pysr_pick | level (2:0, p 0.5) | ahead (-0.0011 [-0.0024, -3.8e-05]) | level (-0.0057 [-0.024, 0.0078]) |
| random:sparse_lin | combined | pysr_pick | level (6:1, p 0.12) | ahead (-0.015 [-0.031, -0.003]) | level (-0.012 [-0.17, 0.16]) |
| random:linear | combined | pysr_pick | level (7:3, p 0.34) | level (-0.0059 [-0.016, 0.0026]) | level (-0.035 [-0.14, 0.058]) |
| random:p>=50 | combined | pysr_pick | ahead (16:0, p 3e-05) | ahead (-0.02 [-0.042, -0.004]) | ahead (-0.12 [-0.22, -0.028]) |
| random:p>=50,N=50 | combined | pysr_pick | level (4:0, p 0.12) | level (-0.001 [-0.024, 0.03]) | ahead (-0.13 [-0.33, -0.0096]) |
| random:p>=50,N=200 | combined | pysr_pick | ahead (10:0, p 0.0019) | ahead (-0.026 [-0.049, -0.0077]) | ahead (-0.24 [-0.43, -0.068]) |
| random:p>=50,N=1000 | combined | pysr_pick | level (2:0, p 0.5) | ahead (-0.025 [-0.072, -0.00021]) | level (0.035 [-0.0029, 0.11]) |
| random | combined | sissopp | ahead (39:3, p 0) | ahead (-0.011 [-0.022, -0.0027]) | ahead (-0.078 [-0.13, -0.025]) |
| random:law | combined | sissopp | level (6:2, p 0.29) | level (0.00037 [-0.0044, 0.0058]) | level (0.044 [-0.029, 0.17]) |
| random:lin_odd | combined | sissopp | level (3:1, p 0.62) | level (-0.022 [-0.054, 0.0086]) | ahead (-0.14 [-0.3, -0.0081]) |
| random:mult_log | combined | sissopp | ahead (10:0, p 0.0019) | level (-0.025 [-0.076, 0.01]) | level (0.02 [-0.1, 0.17]) |
| random:periodic | combined | sissopp | ahead (11:0, p 0.00098) | ahead (-0.012 [-0.023, -0.0031]) | ahead (-0.32 [-0.51, -0.14]) |
| random:rational | combined | sissopp | level (2:0, p 0.5) | level (-0.00078 [-0.0021, 6.4e-05]) | level (-0.014 [-0.036, 0.0018]) |
| random:sparse_lin | combined | sissopp | ahead (7:0, p 0.016) | ahead (-0.0077 [-0.014, -0.0026]) | ahead (-0.062 [-0.12, -0.013]) |
| random:linear | combined | sissopp | ahead (10:1, p 0.012) | level (-0.015 [-0.031, 3.8e-05]) | ahead (-0.1 [-0.19, -0.031]) |
| random:p>=50 | combined | sissopp | ahead (19:0, p 0) | ahead (-0.026 [-0.048, -0.008]) | ahead (-0.091 [-0.18, -0.0038]) |
| random:p>=50,N=50 | combined | sissopp | level (4:0, p 0.12) | level (-0.0076 [-0.034, 0.022]) | level (-0.084 [-0.39, 0.23]) |
| random:p>=50,N=200 | combined | sissopp | ahead (10:0, p 0.0019) | ahead (-0.041 [-0.086, -0.0088]) | ahead (-0.16 [-0.29, -0.052]) |
| random:p>=50,N=1000 | combined | sissopp | level (5:0, p 0.062) | ahead (-0.017 [-0.042, -0.0022]) | level (-0.012 [-0.083, 0.082]) |
| random | combined | v2_new | level (4:0, p 0.12) | level (-0.0074 [-0.03, 0.0084]) | level (0.0085 [-0.019, 0.039]) |
| random:law | combined | v2_new | level (2:0, p 0.5) | level (-0.00071 [-0.0021, 0.00022]) | level (0.058 [-0.0033, 0.18]) |
| random:lin_odd | combined | v2_new | level (2:0, p 0.5) | level (-0.043 [-0.18, 0.052]) | level (-0.0061 [-0.16, 0.14]) |
| random:mult_log | combined | v2_new | level (0:0, p 1) | ahead (-0.00032 [-0.00094, -0]) | level (-0.00061 [-0.0018, 0]) |
| random:periodic | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (0 [0, 0]) |
| random:rational | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (0 [0, 0]) |
| random:sparse_lin | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (0 [0, 0]) |
| random:linear | combined | v2_new | level (2:0, p 0.5) | level (-0.022 [-0.09, 0.025]) | level (-0.003 [-0.078, 0.068]) |
| random:p>=50 | combined | v2_new | level (2:0, p 0.5) | ahead (-0.0013 [-0.0033, -3.7e-05]) | level (3.2e-05 [-0.00088, 0.0012]) |
| random:p>=50,N=50 | combined | v2_new | level (0:0, p 1) | level (0 [0, 0]) | level (0 [0, 0]) |
| random:p>=50,N=200 | combined | v2_new | level (0:0, p 1) | level (-0.001 [-0.0028, 0]) | level (0.00056 [-0.0015, 0.0032]) |
| random:p>=50,N=1000 | combined | v2_new | level (2:0, p 0.5) | level (-0.0025 [-0.0075, 0]) | level (-0.00062 [-0.0018, 0]) |
| random | v2_new | bms | ahead (26:8, p 0.0029) | ahead (-0.042 [-0.076, -0.0091]) | ahead (-0.14 [-0.21, -0.079]) |
| random:law | v2_new | bms | level (3:2, p 1) | ahead (-0.0095 [-0.018, -0.003]) | ahead (-0.084 [-0.22, -0.0025]) |
| random:lin_odd | v2_new | bms | level (1:0, p 1) | level (-0.097 [-0.25, 0.076]) | ahead (-0.29 [-0.49, -0.11]) |
| random:mult_log | v2_new | bms | level (3:3, p 1) | level (0.0016 [-0.015, 0.02]) | level (-0.063 [-0.22, 0.072]) |
| random:periodic | v2_new | bms | ahead (11:0, p 0.00098) | ahead (-0.068 [-0.13, -0.016]) | ahead (-0.4 [-0.58, -0.22]) |
| random:rational | v2_new | bms | level (2:2, p 1) | ahead (-0.0062 [-0.014, -0.00078]) | level (-0.015 [-0.042, 0.0038]) |
| random:sparse_lin | v2_new | bms | level (6:1, p 0.12) | ahead (-0.071 [-0.17, -0.0099]) | level (-0.018 [-0.17, 0.15]) |
| random:linear | v2_new | bms | level (7:1, p 0.07) | level (-0.084 [-0.18, 0.0094]) | ahead (-0.15 [-0.29, -0.024]) |
| random:p>=50 | v2_new | bms | ahead (15:3, p 0.0075) | ahead (-0.087 [-0.14, -0.046]) | ahead (-0.19 [-0.3, -0.085]) |
| random:p>=50,N=50 | v2_new | bms | level (3:1, p 0.62) | ahead (-0.14 [-0.33, -0.0052]) | ahead (-0.27 [-0.53, -0.046]) |
| random:p>=50,N=200 | v2_new | bms | ahead (10:0, p 0.0019) | ahead (-0.076 [-0.13, -0.032]) | ahead (-0.22 [-0.4, -0.068]) |
| random:p>=50,N=1000 | v2_new | bms | level (2:2, p 1) | ahead (-0.069 [-0.13, -0.018]) | level (-0.091 [-0.27, 0.06]) |
| random | v2_new | operon | ahead (32:7, p 7e-05) | level (-0.022 [-0.057, 0.012]) | level (-0.041 [-0.097, 0.011]) |
| random:law | v2_new | operon | level (5:2, p 0.45) | ahead (-0.084 [-0.21, -0.0052]) | ahead (-0.029 [-0.063, -0.0023]) |
| random:lin_odd | v2_new | operon | level (1:4, p 0.38) | level (0.049 [-0.022, 0.17]) | level (-0.056 [-0.24, 0.13]) |
| random:mult_log | v2_new | operon | ahead (10:0, p 0.0019) | level (-0.078 [-0.21, 0.0073]) | level (0.014 [-0.16, 0.19]) |
| random:periodic | v2_new | operon | level (7:1, p 0.07) | level (-0.0056 [-0.013, 0.0003]) | level (-0.05 [-0.2, 0.074]) |
| random:rational | v2_new | operon | level (2:0, p 0.5) | level (-0.00052 [-0.0015, 0.00018]) | level (-0.0041 [-0.014, 0.0043]) |
| random:sparse_lin | v2_new | operon | level (7:0, p 0.016) | level (-0.015 [-0.031, -0.0033]) | ahead (-0.12 [-0.27, -0.013]) |
| random:linear | v2_new | operon | level (8:4, p 0.39) | level (0.017 [-0.021, 0.082]) | level (-0.09 [-0.21, 0.023]) |
| random:p>=50 | v2_new | operon | ahead (14:3, p 0.013) | ahead (-0.036 [-0.09, -0.0011]) | level (-0.046 [-0.14, 0.042]) |
| random:p>=50,N=50 | v2_new | operon | level (6:0, p 0.031) | level (-0.019 [-0.053, 0.017]) | level (-0.11 [-0.43, 0.22]) |
| random:p>=50,N=200 | v2_new | operon | ahead (6:0, p 0.031) | ahead (-0.072 [-0.19, -0.0003]) | ahead (-0.079 [-0.2, -0.0037]) |
| random:p>=50,N=1000 | v2_new | operon | level (2:3, p 1) | level (0.00012 [-0.0059, 0.0068]) | behind (0.035 [0.0003, 0.1]) |
| random | v2_new | pysr | ahead (30:5, p 2e-05) | level (-0.026 [-0.06, 0.0057]) | ahead (-0.1 [-0.17, -0.039]) |
| random:law | v2_new | pysr | level (5:2, p 0.45) | ahead (-0.024 [-0.047, -0.0061]) | ahead (-0.027 [-0.061, -0.0021]) |
| random:lin_odd | v2_new | pysr | level (1:2, p 1) | level (0.021 [-0.057, 0.15]) | level (-0.11 [-0.29, 0.049]) |
| random:mult_log | v2_new | pysr | ahead (8:0, p 0.0078) | level (-0.065 [-0.19, 0.0074]) | level (-0.17 [-0.41, 0.037]) |
| random:periodic | v2_new | pysr | ahead (7:0, p 0.016) | ahead (-0.011 [-0.02, -0.0043]) | ahead (-0.18 [-0.39, -0.0046]) |
| random:rational | v2_new | pysr | level (2:0, p 0.5) | ahead (-0.008 [-0.016, -0.0014]) | level (-0.056 [-0.14, 0.0013]) |
| random:sparse_lin | v2_new | pysr | level (7:1, p 0.07) | ahead (-0.071 [-0.19, -0.0075]) | level (-0.076 [-0.25, 0.1]) |
| random:linear | v2_new | pysr | level (8:3, p 0.23) | level (-0.025 [-0.11, 0.062]) | level (-0.094 [-0.22, 0.026]) |
| random:p>=50 | v2_new | pysr | ahead (16:1, p 0.00027) | ahead (-0.064 [-0.13, -0.014]) | ahead (-0.16 [-0.28, -0.061]) |
| random:p>=50,N=50 | v2_new | pysr | ahead (6:0, p 0.031) | level (-0.12 [-0.34, 0.013]) | ahead (-0.33 [-0.64, -0.019]) |
| random:p>=50,N=200 | v2_new | pysr | ahead (9:0, p 0.0039) | ahead (-0.069 [-0.18, -0.0093]) | ahead (-0.19 [-0.37, -0.046]) |
| random:p>=50,N=1000 | v2_new | pysr | level (1:1, p 1) | ahead (-0.025 [-0.045, -0.0077]) | level (-0.032 [-0.14, 0.072]) |
| random | v2_new | pysr_pick | ahead (26:7, p 0.0013) | level (-0.0033 [-0.021, 0.021]) | ahead (-0.086 [-0.15, -0.022]) |
| random:law | v2_new | pysr_pick | level (3:2, p 1) | ahead (-0.012 [-0.028, -0.0013]) | ahead (-0.08 [-0.21, -0.0058]) |
| random:lin_odd | v2_new | pysr_pick | level (1:4, p 0.38) | level (0.047 [-0.038, 0.18]) | level (-0.052 [-0.24, 0.13]) |
| random:mult_log | v2_new | pysr_pick | ahead (9:0, p 0.0039) | level (-0.031 [-0.082, 0.006]) | level (-0.11 [-0.29, 0.047]) |
| random:periodic | v2_new | pysr_pick | level (5:0, p 0.062) | ahead (-0.0077 [-0.016, -0.00022]) | ahead (-0.26 [-0.47, -0.067]) |
| random:rational | v2_new | pysr_pick | level (2:0, p 0.5) | ahead (-0.0011 [-0.0024, -3.5e-05]) | level (-0.0057 [-0.024, 0.0078]) |
| random:sparse_lin | v2_new | pysr_pick | level (6:1, p 0.12) | ahead (-0.015 [-0.032, -0.003]) | level (-0.012 [-0.17, 0.16]) |
| random:linear | v2_new | pysr_pick | level (7:5, p 0.77) | level (0.016 [-0.027, 0.084]) | level (-0.032 [-0.15, 0.089]) |
| random:p>=50 | v2_new | pysr_pick | ahead (16:2, p 0.0013) | ahead (-0.019 [-0.04, -0.0023]) | ahead (-0.12 [-0.22, -0.029]) |
| random:p>=50,N=50 | v2_new | pysr_pick | level (4:0, p 0.12) | level (-0.001 [-0.024, 0.03]) | ahead (-0.13 [-0.32, -0.01]) |
| random:p>=50,N=200 | v2_new | pysr_pick | ahead (10:0, p 0.0019) | ahead (-0.025 [-0.048, -0.0066]) | ahead (-0.24 [-0.43, -0.072]) |
| random:p>=50,N=1000 | v2_new | pysr_pick | level (2:2, p 1) | level (-0.022 [-0.071, 0.0053]) | level (0.036 [-0.0026, 0.11]) |
| random | v2_new | sissopp | ahead (36:4, p 0) | level (-0.0037 [-0.02, 0.019]) | ahead (-0.087 [-0.14, -0.037]) |
| random:law | v2_new | sissopp | level (5:3, p 0.73) | level (0.0011 [-0.0044, 0.0081]) | ahead (-0.014 [-0.03, -0.002]) |
| random:lin_odd | v2_new | sissopp | level (1:1, p 1) | level (0.021 [-0.058, 0.15]) | ahead (-0.13 [-0.29, -0.0095]) |
| random:mult_log | v2_new | sissopp | ahead (10:0, p 0.0019) | level (-0.024 [-0.072, 0.01]) | level (0.02 [-0.1, 0.17]) |
| random:periodic | v2_new | sissopp | ahead (11:0, p 0.00098) | ahead (-0.012 [-0.023, -0.0031]) | ahead (-0.32 [-0.51, -0.14]) |
| random:rational | v2_new | sissopp | level (2:0, p 0.5) | level (-0.00078 [-0.0021, 7e-05]) | level (-0.014 [-0.035, 0.0019]) |
| random:sparse_lin | v2_new | sissopp | ahead (7:0, p 0.016) | ahead (-0.0077 [-0.014, -0.0026]) | ahead (-0.062 [-0.12, -0.013]) |
| random:linear | v2_new | sissopp | ahead (8:1, p 0.039) | level (0.0067 [-0.034, 0.07]) | ahead (-0.097 [-0.18, -0.029]) |
| random:p>=50 | v2_new | sissopp | ahead (17:0, p 2e-05) | ahead (-0.024 [-0.046, -0.0074]) | ahead (-0.091 [-0.18, -0.0046]) |
| random:p>=50,N=50 | v2_new | sissopp | level (4:0, p 0.12) | level (-0.0076 [-0.034, 0.022]) | level (-0.084 [-0.38, 0.22]) |
| random:p>=50,N=200 | v2_new | sissopp | ahead (10:0, p 0.0019) | ahead (-0.04 [-0.084, -0.0079]) | ahead (-0.16 [-0.29, -0.05]) |
| random:p>=50,N=1000 | v2_new | sissopp | level (3:0, p 0.25) | ahead (-0.015 [-0.034, -0.0022]) | level (-0.012 [-0.081, 0.084]) |
| srbench0 | combined | bms | ahead (9:1, p 0.021) | ahead (-0.023 [-0.047, -0.0057]) | level (-0.051 [-0.14, 0.038]) |
| srbench0 | combined | operon | level (5:12, p 0.14) | behind (0.0013 [0.00028, 0.0026]) | level (0.056 [-0.018, 0.13]) |
| srbench0 | combined | pysr | level (5:9, p 0.42) | level (0.001 [-5.9e-05, 0.0024]) | behind (0.065 [0.0057, 0.14]) |
| srbench0 | combined | pysr_pick | level (6:9, p 0.61) | level (0.001 [-4.6e-05, 0.0024]) | level (0.041 [-0.039, 0.13]) |
| srbench0 | combined | sissopp | ahead (13:0, p 0.00024) | ahead (-0.041 [-0.074, -0.016]) | ahead (-0.089 [-0.18, -0.0057]) |
| srbench0 | v2_600 | bms_600 | level (9:5, p 0.42) | - | - |
| srbench0 | v2_600 | operon_600 | level (3:11, p 0.057) | - | - |
| srbench0 | v2_600 | pysr_600 | level (4:11, p 0.12) | - | - |
| srbench0 | combined_600 | bms_600 | level (9:5, p 0.42) | - | - |
| srbench0 | combined_600 | operon_600 | level (4:12, p 0.077) | - | - |
| srbench0 | combined_600 | pysr_600 | level (5:12, p 0.14) | - | - |
| srbench1 | combined | bms | level (8:2, p 0.11) | ahead (-0.033 [-0.06, -0.012]) | level (-0.086 [-0.18, 0.0086]) |
| srbench1 | combined | operon | behind (2:14, p 0.0042) | level (0.00088 [-0.00036, 0.0024]) | level (0.05 [-0.0056, 0.11]) |
| srbench1 | combined | pysr | level (5:7, p 0.77) | level (0.00056 [-0.00064, 0.0021]) | level (0.022 [-0.035, 0.088]) |
| srbench1 | combined | pysr_pick | level (5:8, p 0.58) | level (-0.018 [-0.056, 0.0018]) | level (0.017 [-0.046, 0.085]) |
| srbench1 | combined | sissopp | ahead (14:1, p 0.00098) | ahead (-0.041 [-0.074, -0.016]) | level (-0.069 [-0.14, 0.0054]) |
| srbench1 | v2_new_600 | bms_600 | level (7:4, p 0.55) | - | - |
| srbench1 | v2_new_600 | operon_600 | behind (2:12, p 0.013) | - | - |
| srbench1 | v2_new_600 | pysr_600 | level (7:7, p 1) | - | - |
| srbench1 | v2_new_600 | pysr_600_pick | level (7:7, p 1) | - | - |
| wide | combined | bms | ahead (17:1, p 0.047) | level (-0.00038 [-0.0011, 2.5e-05]) | level (-0.019 [-0.048, 0.00068]) |
| wide | combined | operon | ahead (45:0, p 3e-05) | ahead (-0.0058 [-0.017, -1.1e-05]) | ahead (-0.023 [-0.045, -0.0061]) |
| wide | combined | pysr | ahead (27:1, p 0.0012) | ahead (-0.003 [-0.0074, -7.3e-05]) | level (-0.0012 [-0.0043, 0.00096]) |
| wide | combined | pysr_pick | ahead (33:2, p 0.00043) | ahead (-0.00086 [-0.0022, -3e-06]) | ahead (-0.013 [-0.033, -0.00094]) |
| wide | combined | sissopp | ahead (48:0, p 0.0019) | ahead (-0.0031 [-0.0071, -6e-05]) | ahead (-0.09 [-0.22, -0.00099]) |
| wide | combined | v2_new | level (7:2, p 0.38) | ahead (-0.0012 [-0.0035, -7e-06]) | ahead (-0.0065 [-0.017, -4e-06]) |
| wide | v2_new | bms | level (14:3, p 0.16) | level (0.00085 [-0.00049, 0.003]) | level (-0.012 [-0.033, 0.0007]) |
| wide | v2_new | operon | ahead (42:2, p 3e-05) | level (-0.0046 [-0.014, 9.6e-05]) | level (-0.017 [-0.041, 0.0026]) |
| wide | v2_new | pysr | ahead (25:4, p 0.0044) | ahead (-0.0018 [-0.0044, -6e-05]) | level (0.0054 [-0.0028, 0.017]) |
| wide | v2_new | pysr_pick | ahead (31:5, p 0.0013) | level (0.00037 [-0.00032, 0.0014]) | level (-0.0066 [-0.029, 0.0094]) |
| wide | v2_new | sissopp | ahead (43:0, p 0.0019) | level (-0.0018 [-0.0052, 1.9e-05]) | ahead (-0.083 [-0.21, -0.00098]) |
| real_120s | combined | operon | - | level (-0.0069 [-0.037, 0.034]) | level (-0.054 [-0.16, 0.044]) |
| real_120s | v2_new | operon | - | level (0.0071 [-0.025, 0.049]) | level (0.019 [-0.089, 0.12]) |
| real_600s | v2_new | sissopp | - | level (-0.065 [-0.16, 0.008]) | level (0.054 [-0.073, 0.18]) |
| real_120s | combined | sissopp | - | ahead (-0.097 [-0.18, -0.037]) | level (-0.068 [-0.15, 0.011]) |
| real_120s | v2_new | sissopp | - | ahead (-0.083 [-0.16, -0.026]) | level (0.0051 [-0.12, 0.13]) |
| real_600s | v2_new | operon | - | level (-0.012 [-0.072, 0.04]) | level (0.053 [-0.08, 0.18]) |
| real_600s | v2_new | pysr | - | level (-0.054 [-0.11, 0.0025]) | level (0.069 [-0.058, 0.21]) |
| real_600s | v2_new | pysr_pick | - | level (-0.044 [-0.12, 0.022]) | level (0.088 [-0.037, 0.22]) |
| real_600s | v2_new | bms | - | level (-0.031 [-0.066, 0.014]) | level (0.11 [-0.0033, 0.23]) |
| real_120s | combined | pysr | - | ahead (-0.093 [-0.16, -0.029]) | level (-0.035 [-0.12, 0.055]) |
| real_120s | v2_new | pysr | - | ahead (-0.079 [-0.15, -0.014]) | level (0.038 [-0.085, 0.17]) |
| real_120s | combined | pysr_pick | - | level (-0.051 [-0.1, 0.0058]) | level (-0.0011 [-0.096, 0.089]) |
| real_120s | v2_new | pysr_pick | - | level (-0.037 [-0.092, 0.017]) | level (0.072 [-0.059, 0.2]) |
| real_120s | combined | bms | - | ahead (-0.063 [-0.11, -0.0074]) | level (-0.05 [-0.14, 0.04]) |
| real_120s | v2_new | bms | - | level (-0.049 [-0.097, 0.003]) | level (0.023 [-0.1, 0.15]) |

### Random suite, right answers by part (120 s; in brackets: truth somewhere on the front)
| part | n | v2 | v2_new | combined | pysr | pysr_pick | operon | bms | sissopp | susier_Lp | susier_pairs | boom | lasso |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| law | 17 | 7 | 7 | 9 | 4 [12] | 6 | 4 [11] | 6 | 5 | 0 | 0 | 0 | 0 |
| sparse_lin | 17 | 15 | 15 | 15 | 9 [15] | 10 | 8 [17] | 10 | 8 | 16 | 9 | 12 | 0 |
| lin_odd | 17 | 0 | 1 | 3 | 2 [4] | 4 | 4 [7] | 0 | 1 | 0 | 0 | 0 | 0 |
| mult_log | 17 | 8 | 14 | 14 | 6 [15] | 5 | 4 [12] | 14 | 4 | 1 | 1 | 0 | 0 |
| periodic | 17 | 9 | 11 | 11 | 4 [9] | 6 | 5 [12] | 0 | 0 | 0 | 0 | 0 | 0 |
| rational | 17 | 1 | 2 | 2 | 0 [0] | 0 | 0 [0] | 2 | 0 | 0 | 0 | 0 | 0 |
| linear (sparse_lin + lin_odd) | 34 | 15 | 16 | 18 | 11 [19] | 14 | 12 [24] | 10 | 9 | 16 | 9 | 12 | 0 |
| p < 50 | 59 | 27 | 28 | 30 | 18 [35] | 23 | 14 [32] | 22 | 13 | 7 | 6 | 3 | 0 |
| p >= 50 | 43 | 13 | 22 | 24 | 7 [20] | 8 | 11 [27] | 10 | 5 | 10 | 4 | 9 | 0 |
| p >= 50, N = 50 | 9 | 5 | 6 | 6 | 0 [7] | 2 | 0 [9] | 4 | 2 | 5 | 2 | 4 | 0 |
| p >= 50, N = 200 | 19 | 7 | 12 | 12 | 3 [7] | 2 | 6 [11] | 2 | 2 | 4 | 2 | 4 | 0 |
| p >= 50, N = 1000 | 15 | 1 | 4 | 6 | 4 [6] | 4 | 5 [7] | 4 | 1 | 1 | 0 | 1 | 0 |

## Host speed
In every cell (`host`, `host_known`, `host_factor`). Factor = time relative to the reference host.
- Corrected: v2 on classic, wide, linreg, poisson, odd, nguyen, autofe; the sin/cos reruns of PySR and Operon.
- Known but **not** corrected, so these packages had less than 120 reference seconds: PySR new_forms 1.62, fair_term and random 1.75; BMS 1.69-2.23.
- Unknown: gplearn, SISSO++, SINDy, autofeat, linear packages, bl-grid, bl-ref. Most of these stop well before the limit.

## Operators
v2 has + - * / square cube sqrt inverse exp log sin cos.

Corrected on 22 December, 18:58 UTC: until then this table described the first runs, before the reruns. For the current cells:

| package | missing | where |
|---|---|---|
| PySR, Operon | none | all current cells are from the reruns with sin and cos; the runs without them are history |
| BMS | none (it also has tan, sinh, cosh, tanh, powers, factorial) | all suites |
| gplearn | none | |
| SISSO++ | cube (reachable as a product) | sin and cos are in all 12 suites: all 1,069 rows come from `sisso_dims.py` (every row has its per-dimension output, which `sisso_ref.py` does not write). No cell rests on `sisso_ref.py` |
| SISSO++, large p | smaller feature space, by size: one operator level (rung 1) on linreg 50, poisson 12, random 43 rows; raw inputs only (rung 0) on linreg 10 rows | all other rows rung 2 |
| SINDy | sqrt, quotients | fixed library: cubic polynomials, sin, cos, exp, log, 1/x |
| autofeat | sin, cos | all suites; this is its default list |

PySR and Operon have no cube or inverse node, but reach both with * and /.

## Final pick of the other packages
- **PySR: the default "best" fails at high noise.** It takes the best score among all formulas with loss up to 1.5x the lowest, so an underfit formula can win. (An earlier version of this note called the default right, from 16 cases with little noise. That was wrong as a general statement.) Fresh draws, 45 s: random, 24 draws: default 1, length rule (N log mse + complexity log N) 6, truth on the front 9. Poisson suite, 12 fits at N = 1000: 0, 5, 6. 9 of the 24 draws have noise types that the grid leaves out (nb2, nb10, t3, gamma5); on the other 15: 1, 4, 7. See the next section.
- **BMS: the pick is fine.** It returns the visited model with the minimum description length, as its authors propose. 16 fresh cases, 45 s: truth returned 8, truth among the 60 best models visited 8, none lost.
- **SISSO++: screen size stays at 100, with a caveat.** After sin/cos were added, fair_term fell from 16 to 12 right: in the 5 losses the truth is in none of the three models, so the dimension rule is not the cause. Truth among the three models, screen 150 against 100:
  - 8 fair_term laws, fresh noise (seeds 50, 51; some laws picked because they had been lost): 11 against 4 of 16, no loss (`audit/audit_sisso_sis.py`).
  - 42 new random laws outside the grid: 4 against 4, no draw differs (`audit/audit_sisso_screen.py`).
  - Rule fixed before the second test: change only if better there with p < 0.05. It is not, so 100 stays. With only 4 truths found, that test could hardly show a small gain. Time was no obstacle: at most 145 s on a host 1.81x slower than the reference, about 80 s.
  - Consequence: on fair_term, and probably on similar short physical laws, the SISSO++ numbers are likely too low.
- **SISSO++: BIC is the wrong rule.** 23 laws, fresh draws (seed 50), each without and with sin/cos (46 fits); most laws were chosen because the BIC version had recovered them in the grid, which favours BIC. In 29 fits some dimension is the exact truth. Picked by BIC 8, 5-fold CV minimum 22, CV with the one-standard-error rule 29; where the truth is not one term (10): 3, 7, 10. BIC charges for coefficients but not for the search over thousands of features. The package has no selection rule (its wrapper predicts with the largest dimension, default 1) and its default operators include sin and cos. The SISSO++ paper (arXiv 2305.01242) states CV for the number of residuals, not for the dimension; the package docs could not be reached. Every stored SISSO++ row needs a rerun. Data: `results/audit_sisso_dim.jsonl`.
- **v2: sometimes loses a truth it holds.** The 16 cases of the BMS test plus 5 more new_forms laws: returned 14 of 21, held 16 (among its 60 best structures). Lost 2: N07 (second place, 0.3 log units behind) and N09 (15th, 5.3 behind). With the grid misses above (4 of 14 held in the top 20), v2 also has an upper bound above its count, so a PySR or Operon front count must not be set against v2's single pick. Data: `results/audit_found_lost.jsonl`. No time limit here, so these counts are not a comparison with BMS at 45 s.
- **gplearn: no found truth is lost.** Same 16 cases: returned 0, and 0 among the best of its last generation and their ancestors, by fitness or by the length rule (gplearn drops other programs, so those could not be checked). The search fails, not the pick.
