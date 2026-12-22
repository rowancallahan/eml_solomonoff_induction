# SRBench ground-truth problems (Feynman + Strogatz)

Code: `srbench.py` (one file; `python srbench.py run METHODS SEEDS NOISES subset`, `table`). Per-run rows: `results/srb_run.jsonl`.
Published reference (not rerun): `results/srbpub_published_2021.csv`. Figure: `figures/srbench_rates.png`.

## Scope actually run (reduced; the full 133 x 4 noise x 3 seed plan was ~6 h per cell and did not fit)
- 54 problems: every 3rd of the 119 PMLB Feynman problems (40) + all 14 Strogatz. **Seed 0, noise 0 and 0.01 only.** Noise 0.001 / 0.1 and more seeds: NOT run.
  (A few rows from the earlier full sweep exist in the jsonl for other problems / noise; they are excluded from the table.)
- Data: PMLB (real files), 1000 sampled rows (SRBench: 10 000), 75/25 split. Noise: `y += noise * rms(y) * N(0,1)`; levels 0 and 0.01 run.
- Budget: **120 s wall clock per problem for every method**, 1 thread, hard cap (120 s + 5 s). A run that does not return by the cap
  has no model: it counts as unsolved / inaccurate (`no_result` column). Macro and v2 cannot stop early on their own, so the cap hits them
  on larger problems; Operon/BMS/gplearn use the full budget by design.
- Solved: SRBench criterion (sympy `simplify(true - model)` or `(true / model)` constant, all Floats rounded to 3 decimals; 60 s simplify limit = unsolved).
  `solution_clean` = same after float hygiene applied to every method (|c| < 1e-8 -> 0, c within 1e-6 of an integer -> integer): macro and Operon return
  exact structures with `1.0000000002` / `1e-16` constants that the strict check rejects. Accuracy = R^2 > 0.999 on the noisy test split.
- Methods: macro = our macro-grammar pipeline (`macro_eml.posterior`, top model, adapter checks sympy == fitted model);
  operon = pyoperon 0.6.2 (add,sub,mul,div,exp,log,sqrt,square,sin,cos, max length 30); bms = Guimera machine scientist (original Bitbucket code);
  gplearn = 1000 pop., warm-started generations until the budget; v2 = graph model v2 (`graph_eml.py` / `bench_unified.fit` from origin/fast-path 473bdb0,
  generating noise = normal, domain rule = higher marginal likelihood of normal / lognormal; its files were copied from that branch, not edited).
- PySR: `pip install pysr` works but needs Julia from julialang-s3.julialang.org, which the sandbox proxy blocks (403). Not run. It is also absent from the
  published 2021 ground-truth results, so there is no PySR reference column.

## Results (54 problems, seed 0, 120 s)
### noise 0
| method | solution rate (strict) | solution rate (clean) | accuracy rate R^2>0.999 | mean secs | no result (cap / crash) |
|:--|--:|--:|--:|--:|--:|
| v2 (graph model) | 0.370 | 0.352 | 0.611 | 50.6 | 13 |
| bms | 0.352 | 0.370 | 0.574 | 120.9 | 0 |
| macro (ours) | 0.241 | 0.370 | 0.556 | 72.2 | 10 |
| operon | 0.259 | 0.389 | 0.537 | 118.7 | 0 |
| gplearn | 0.111 | 0.111 | 0.130 | 121.0 | 2 |

### noise 0.01 (same problems, same budget)
| method | solution (strict) | solution (clean) | accuracy | mean secs | no result |
|:--|--:|--:|--:|--:|--:|
| v2 (graph model) | 0.148 | 0.130 | 0.593 | 50.3 | 7 |
| bms | 0.315 | 0.315 | 0.463 | 120.9 | 0 |
| macro (ours) | 0.130 | 0.278 | 0.519 | 62.0 | 7 |
| operon | 0.130 | 0.130 | 0.463 | 120.7 | 2 |
| gplearn | 0.093 | 0.093 | 0.130 | 120.9 | 3 |

Feynman (40) / Strogatz (14) at noise 0, strict solution / accuracy: v2 0.325 / 0.475 and 0.50 / 1.00; macro 0.15 / 0.50 and 0.50 / 0.71; operon 0.325 / 0.575 and 0.07 / 0.43;
bms 0.375 / 0.60 and 0.29 / 0.50; gplearn 0.125 / 0.15 and 0.07 / 0.07 (`python srbench.py table` prints all).
By input count (strict solution): v2 .56 (p<=2), .46 (p=3), .17 (p>=4); macro .56 / .33 / .00; bms .33 / .38 / .35; operon .22 / .31 / .26.
(Runs that hit the cap are counted in the p>=4 bucket; most are p >= 4.)
macro: 4 runs were killed by the kernel for memory when run 4-wide (macro at p = 5 is heavy) and re-run alone; 1 crash on `strogatz_bacres1` (`np.log2` on an int object
array inside macro_eml, not fixed: file not owned here).

Published SRBench 2021 (reference only, NOT rerun; 130 problems, 10 000 rows, 10 seeds, up to 8 h budget), noise 0, solution / accuracy:
AIFeynman 0.541 / 0.744, GP-GOMEA 0.271 / 0.711, Operon 0.160 / 0.853, DSR 0.197 / 0.216, gplearn 0.156 / 0.286, AFP_FE 0.262 / 0.550.
Not comparable in budget or size; our Operon at 120 s solves more (0.26 vs 0.16) but is less accurate (0.54 vs 0.85) because of 1000 rows and 120 s.

## Verdict
- Sample is tiny (54 problems, one seed, one noise level): differences of ~0.05 are 3 problems and are noise. No claim of a winner among v2, bms, operon, macro.
- v2 and macro lead on low-dimensional problems (p <= 2: solution 0.56 vs 0.2-0.3 for the baselines) but both lose everything on p >= 4 because they hit
  the time cap (v2 13 / 54, macro 10 / 54 without a result). Under an equal 120 s budget they do not scale to the larger Feynman problems; BMS and Operon degrade gracefully.
- Under the strict SRBench check v2 is nominally first (0.37) and our macro pipeline is behind Operon and BMS (0.24 vs 0.26 / 0.35); the gap closes to a tie once float noise is cleaned (0.37).
- Noise 0.01: strict solution rate falls for every method except gplearn-ish flat ones; BMS holds best (0.35 -> 0.32), v2 drops 0.37 -> 0.15, Operon 0.26 -> 0.13, macro 0.24 -> 0.13.
  v2 keeps the highest accuracy rate (0.59) but its MAP is no longer the exact structure in most cases. So on this sample our methods do NOT show better noise robustness
  than BMS; noise 0.001 and 0.1 and further seeds are not run.
- Housekeeping: 3 v2 rows at noise 0.01 were run twice by mistake (after a file truncation that was restored from git); the table keeps the last row per method / problem / noise.

---
# Follow-up (coordinator requests): v2 at graph-v2 fbadc8b, noise-loss diagnosis, longer budgets
All rows carry `budget` (and `code` for v2 variants). `v2` = origin/fast-path 473bdb0 (first table above), **`v2b` = origin/graph-v2 fbadc8b** (current canonical).
Same 54 problems, seed 0, 1000 rows, 1 thread. Files: `results/srb_run.jsonl` (120 s), `srb_run600.jsonl`, `srb_run1800.jsonl`, `srbdiag_v2b.jsonl`.

## 1. v2b at 120 s (noise 0 / 0.01)
| code | noise | solution strict | clean | acc R2>.999 | mean secs | no result (cap) |
|:--|--:|--:|--:|--:|--:|--:|
| v2 473bdb0 | 0 | .370 | .352 | .611 | 50.6 | 13 |
| v2b fbadc8b | 0 | .352 | .352 | .463 | 53.8 | 29 |
| v2 473bdb0 | 0.01 | .148 | .130 | .593 | 50.3 | 7 |
| v2b fbadc8b | 0.01 | .130 | .130 | .481 | 60.2 | 22 |
fbadc8b hits the 120 s cap far more often (29 vs 13 of 54); on finished runs the solution rate is about the same.

## 2. Why v2b "loses" at noise 0.01 (14 problems solved at noise 0, not at 0.01; `diag`)
The noise-0 MAP structure (snapped constants) is re-scored on the noisy data and compared with the noisy MAP (lp = lev + lpr; search / prior / likelihood miss as in paper-benchmarks diagnose.py).
Not hand-coded truth trees: "truth" = the structure v2b found at noise 0.
- **10 / 14 same structure**: the noisy MAP IS the true structure; the strict SRBench check fails only on constants (e.g. `0.99938*x1*x2 - 0.011`, `12.5669` for 4 pi, intercept ~1e-2): III_21_20, III_7_38, I_12_5, I_34_27, II_4_23, barmag1/2, lv1, glider2, vdp1.
- **2 / 14 search misses** (noise-0 structure scores higher on the noisy data than the found MAP): predprey1 (lp 87.3 vs 47.8), predprey2 (245.8 vs 225.4).
- 2 / 14 near-ties (< 1 nat): II_38_14 (prior side, 0.7 nats), II_15_5 (equal lp). No sign that the Occam charge drops true terms.
So most of the noise loss in the table is the exact-constant check (free constants are not snapped under noise), not lost structure; genuine search failures are 2 / 14.

## 2b. Where the time goes in the 29 capped v2b runs (noise 0)
Re-run at a 601 s budget (label only; `results/srb_run601.jsonl`) with fit1's diagnostics: `fit_s` = v2b fit seconds, `expanded` / `deep_mass` from fit1,
`sw` = [shallow sweeps, deep sweeps], `ns` = n_scored (structures scored), `v2_old` = the 473bdb0 run of the same problem at 120 s (cap or seconds).
26 of 29 finished within 606 s (the other 3: test_18, test_20, test_8 hit even that; no stats).

| problem             |   p |   fit_s | expanded   |   deep | sw       |   ns | v2_old    |
|:--------------------|----:|--------:|:-----------|-------:|:---------|-----:|:----------|
| feynman_II_10_9     |   3 |      59 | True       |      1 | [40, 40] | 1296 | done 79s  |
| feynman_I_15_3t     |   4 |      62 | True       |      1 | [11, 40] | 1345 | done 85s  |
| feynman_I_30_3      |   3 |      78 | True       |      1 | [40, 40] | 1784 | done 60s  |
| feynman_III_15_27   |   3 |      79 | True       |      1 | [40, 40] | 1085 | done 58s  |
| feynman_II_34_11    |   4 |      79 | True       |      1 | [40, 40] | 1296 | done 113s |
| feynman_I_39_22     |   4 |      79 | True       |      1 | [40, 40] | 1353 | done 95s  |
| feynman_I_32_5      |   4 |      81 | True       |      1 | [40, 40] | 1745 | cap       |
| feynman_I_6_2b      |   3 |      94 | True       |      1 | [40, 40] | 1635 | done 101s |
| feynman_I_38_12     |   4 |      97 | True       |      1 | [40, 40] | 1421 | cap       |
| feynman_test_5      |   4 |     108 | True       |      1 | [40, 40] | 1374 | cap       |
| feynman_I_27_6      |   3 |     116 | True       |      1 | [40, 40] | 1726 | done 89s  |
| feynman_III_10_19   |   4 |     123 | True       |      1 | [11, 40] | 1845 | cap       |
| feynman_II_35_21    |   5 |     123 | True       |      1 | [12, 40] | 3004 | cap       |
| feynman_II_27_16    |   3 |     139 | True       |      1 | [40, 40] | 1355 | done 69s  |
| feynman_test_12     |   5 |     142 | True       |      1 | [40, 40] | 1979 | done 48s  |
| feynman_I_50_26     |   4 |     166 | True       |      1 | [40, 40] | 1830 | done 45s  |
| feynman_test_15     |   4 |     167 | True       |      1 | [10, 40] | 1750 | cap       |
| strogatz_shearflow2 |   2 |     174 | True       |      1 | [10, 40] | 1172 | done 49s  |
| feynman_II_6_15b    |   4 |     188 | True       |      1 | [11, 40] | 1616 | cap       |
| feynman_I_43_16     |   4 |     197 | True       |      1 | [40, 40] | 1286 | cap       |
| feynman_test_1      |   7 |     197 | True       |      1 | [40, 40] | 3731 | done 113s |
| feynman_I_12_11     |   5 |     221 | True       |      1 | [40, 40] | 2291 | done 32s  |
| feynman_I_24_6      |   4 |     221 | True       |      1 | [40, 40] | 1751 | cap       |
| feynman_II_34_29b   |   5 |     225 | True       |      1 | [40, 40] | 2838 | done 88s  |
| feynman_I_44_4      |   5 |     248 | True       |      1 | [40, 40] | 2820 | done 54s  |
| feynman_III_14_14   |   5 |     309 | True       |      1 | [40, 40] | 3305 | cap       |

- Every run that finished went through the expanded stage (`expanded` True, `deep_mass` 1.0 for all 26): there is no "not expanded" control here, so these rows cannot separate "expanded stage" from "deep moves" as the cause.
  What they show: fit time grows with p and with n_scored (p <= 3: median 94 s, p >= 4: median 166 s; ns 1085 at 59 s up to 3731 at 197 s and 3305 at 309 s); 15 of 26 need more than 120 s.
- The old 473bdb0 run finished at 120 s on 16 of these 26 (typically 45-113 s) and capped on 10. On problems both finish, fbadc8b is 1.5-7x slower
  (I_12_11 32 s vs 221 s, test_12 48 s vs 142 s, I_50_26 45 s vs 166 s, I_44_4 54 s vs 248 s).
- In the shallow stage the sweep count is 40 for most problems but only 10-12 for 7 of them (III_10_19, II_35_21, test_15, II_6_15b, I_15_3t, shearflow2, ...): the shallow stage stopped early there; the later stage then runs the full 40 sweeps.
- To locate the slowdown inside the expanded stage, a run with the expansion switched off (or per-stage timing) is needed; I did not change v2 code.

## 3. Longer budgets (noise 0)
Hard set = the 35 problems v2b did not solve at 120 s (29 of them capped). The set is chosen by v2b's failures, so it is not hard for the others (BMS solves 9, Operon 7 of them at 120 s).
35 hard problems, strict / clean / acc / mean secs / no result:
| method | 120 s | 600 s |
|:--|:--|:--|
| v2b | 0 / 0 / 6 / 69 / 29 | **14** / 13 / 28 / 215 / 3 |
| bms | 9 / 9 / 18 / 121 / 0 | 9 / 11 / 24 / 601 / 1 |
| operon | 7 / 10 / 16 / 120 / 0 | 7 / 10 / 18 / 204 / 0 |
v2b's cap losses were mostly "too slow", not "cannot find": 14 of 35 solved at 600 s. The 3 still capped were run at 1800 s: test_20 solved (1254 s, though R2 < .999 on the test split), test_8 returned a model (617 s) the 60 s simplify check could not decide (counted unsolved; R2 > .999), test_18 not solved (1781 s).
More time does not help BMS (same 9 strict) or Operon (stops itself at ~200 s, default 1000 generations, so its 600 s budget is not fully used).

All 54 problems, solved strict (clean) / acc:
| method | budget | strict | clean | acc |
|:--|:--|--:|--:|--:|
| bms | 120 s | 19 | 20 | 31 |
| bms | 600 s | 20 | 23 | 40 |
| operon | 120 s | 14 | 21 | 29 |
| operon | 600 s | 14 | 21 | 31 |
| v2b | 120 s | 19 | 19 | 25 |
| v2b | within 600 s: 120 s on the 19 solved at 120 s (a run that ended before 120 s gives the same answer at 600 s, so those rows are reused), 600 s on the other 35 | 33 | 33 | 48 |
| v2b | + 1800 s for the 3 still capped at 600 s (test_20 solved at 1254 s) | 34 | 33 | 48 |
The v2b "mixed" row is not a clean equal-budget run: v2b was re-run at 600 s only where it failed at 120 s (v2b at 600 s on all 54 was not run; the 19 it solved at 120 s are assumed to stay solved).
Even so, the baselines got 600 s on all 54, so the comparison is not unfair to them. Reading: with 5x more time v2b solves ~34/54 strictly vs BMS 20 and Operon 14, and gets 48/54 R2 > .999 vs 40 and 31.
Caveats: one seed, one noise level, 54 problems; the SRBench check is strict on constants (clean column is more lenient); v2b mean time 215 s on the hard set vs the full 600 s for BMS.

---
# Baselines at 600 s on all 54 problems (PySR, BMS, Operon), noise 0 and 0.01 (seed 0, 1 thread)
Rows: `results/srb_pysr600*.jsonl`, `srb_run600.jsonl` (BMS / Operon clean, default generations), `srb_bms600_n001*.jsonl`, `srb_operon600_n0*.jsonl` (operon_full). Same strict check, 3-decimal rounding (as SRBench).
PySR 2.7.3, Julia 1.13.5: same settings as `rand_base.py` (origin/rand-bench-2): serial, deterministic, maxsize 30, unary exp/log/sqrt/square/sin/cos, random_state 0, default best pick;
the whole Pareto front is stored in `info.front` (rows after the 1% run started; the early 1% rows were rerun). `secs` includes ~10 s Julia start-up.
Operon `operon_full` = generations 1e6 (uses the whole budget), whole front stored at 17 digits, headline model = pyoperon MDL pick (`operon_pick.py`, origin/grid-audit).
The earlier "operon" rows (default generations) stop themselves at ~190 s.

| noise | method | strict | clean | R2 > .999 | median secs | notes |
|--:|:--|--:|--:|--:|--:|:--|
| 0 | PySR | 39 | 39 | 52 | 615 | 1 sympy-check timeout (unsolved) |
| 0 | BMS | 20 | 23 | 40 | 601 | |
| 0 | Operon (default generations) | 14 | 21 | 31 | 186 | stops by itself |
| 0 | Operon full (MDL pick) | 20 | 31 | 52 | 601 | 5 check timeouts; uses the whole budget |
| 0 | v2b fbadc8b, mixed budget (120 s on 19, 600 s on 35) | 33 | 33 | 48 | -- | 3 still capped at 600 s; see above |
| 0.01 | PySR | 27 | 27 | 46 | 623 | 2 check timeouts |
| 0.01 | BMS | 22 | 22 | 37 | 601 | 3 check timeouts |
| 0.01 | Operon full (MDL pick) | 9 | 9 | 49 | 601 | 3 check timeouts |
(v2b at 0.01 was only run at 120 s: strict 7 / acc 26 of 54, not comparable.)

Fixes during these runs (all in `srbench.py`): `solved()` blocked forever when the sympy child crashed (the finished model was lost as "hard timeout"): now a crashed child counts as unsolved and the model is kept;
a timed-out check is now killed with `p.kill()` (a process that loaded Julia blocks SIGTERM). Old rows are kept in `results/srbold_*.jsonl`. 19 PySR 600 s fits that ran beside a possible stray check
were rerun: no strict verdict changed.
Honest reading: at 600 s PySR is clearly the strongest on exact recovery (39/54 at noise 0, 27/54 at 1%); BMS keeps its count under noise (20 -> 22); Operon with the full budget and its MDL pick has top R2 (52/54 at 0, 49/54 at 1%) but the exact formula far less often (20 -> 9 strict; 31 -> 9 after float cleanup at 0 vs 1%).
v2b at 600 s on the problems it failed at 120 s (33 of 54 within 600 s) is below PySR and above BMS / Operon at noise 0; there is no like-for-like v2b number at 1% noise at 600 s.

---
# Final version (CODE 6aac3e15, search-additive) at 600 s wall: `results/srb_final1_600.jsonl`
Driver `grid_all.py` 77a2a7f (+ bc68726 fix: the fit's row is printed before the intercept test) from origin/search-additive, run from a scratch worktree; the only local change: host factor F fixed to 1.0
(fit budget .92 x 600 = 552 s, ~600 s wall in total, as the rivals' 600-615 s), the calibration value is stored in every row as `measured_host_factor` (1.379 for the first 43 rows, 1.839 after the restart on the fixed driver;
this host's speed drifts, so use the per-row value). 4 parallel jobs, 1 thread each, 9 GB address space, same 4 wide as the rivals. 54 problems x noise 0 and 0.01, seed 0, 108 rows, all status ok.
Data / check code: pinned `srbench.py` 343ced2 (has the crashed-check and p.kill fixes). Column = `eq` (fixed beforehand); `strict` = SRBench check and r2_clean > .9999 (the guard; changed 0 of 108 rows); struct = refit with every Float free to the noiseless target, 1e-6 relative.
Rows: the host had the fixed driver for all rows from 43 on; 43 rows ran on the first driver. `feynman_I_50_26@0.01` was reported lost on another host by the old driver bug; here its row was complete (status ok), so no rerun was needed (`rerun_after_driver_fault` = false in all rows).

| noise | method | strict | clean | struct | R2 > .999 | median secs |
|--:|:--|--:|--:|--:|--:|--:|
| 0 | **final1 (ours)** | 36 | 36 | 38 | 51 | 279 (stops early) |
| 0 | PySR | 39 | 39 | 42 | 52 | 615 |
| 0 | Operon full (MDL) | 20 | 31 | 41 | 52 | 601 |
| 0 | BMS | 20 | 23 | 32 | 41 | 601 |
| 0.01 | **final1 (ours)** | 13 | 13 | 38 | 46 | 218 |
| 0.01 | PySR | 27 | 27 | 32 | 46 | 623 |
| 0.01 | Operon full (MDL) | 9 | 9 | 41 | 49 | 601 |
| 0.01 | BMS | 21 | 21 | 29 | 37 | 601 |
Plain reading: at 600 s wall the final version is 3 below PySR on the strict count at noise 0 (36 vs 39) and 14 below at 1% (13 vs 27), where strict mostly tests constant formatting; on structure it is ahead of PySR at 1% (38 vs 32)
and level with Operon (38 vs 41), and the R2 > .999 count equals PySR's (46). The previous v2b (fbadc8b) had 33 strict at noise 0 with a mixed 120/600 s budget.
