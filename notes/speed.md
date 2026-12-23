# Speed (branch `speed`, cut from graph-v2 19b5e75, code fbadc8b)

Goal: fit faster and reach depth sooner at equal or better parsimony, recovery and calibration. Headline budget: graph_eml.py + bench_unified.py <= 500 lines.
Sub-branches: git cannot hold `speed/<idea>` next to `speed`, and only `speed` may be pushed, so each idea is a local branch `speed-<idea>` whose diff is
`notes/speed_patches/<idea>.patch` (against `speed-budget`; `budget.patch` against fbadc8b). Harness: `speed_bench.py`; helpers (fit replay, lasso-free rand runner): `tools_speed/`. Rows: `results/speed/`.

## 1. Profile (cProfile + LM counters; fbadc8b vs 473bdb0; SRBench II_27_16, I_39_22, I_12_11, II_34_29b, shearflow2, noise 0)
- `deep` is not the cost: 3-18 s of 200 s (1.5-9 %). Every move of the expanded stage is dominated by `state -> fit -> least_squares`.
- Exact refits: II_27_16 spends 220 s of 300 s in least_squares at fbadc8b, 28.7 s of 102 s at 473bdb0 (calls 7306 vs 2407, function evaluations 1.82 M vs 0.25 M).
  Cause: `state()` now runs NST = 4 cold grid starts per structure (473bdb0: one start from the passed constants).
- 28-43 % of LM fits hit max_nfev = 40 (len(v) + 1) and take ~85 % of LM time. About half of all fit time goes to fits that end rank-deficient (-inf) after the full LM budget.
- Inside a fit `jac` re-evaluated every free-constant tree once per constant, and f / jac rebuilt the design at the same point (57.8 M `ev` calls, 77 s).
- Multi-start is needed: another start beats start 0 by > 1 nat in 2-54 % of states, start 0 is -inf while another is finite in 5-21 %.
- Pool build: 30-47 s per full build at p = 3-4 (N = 750), two per problem (normal, lognormal): library 17-33 s (depends on X only), screen 23 s, refit of singles 7 s.
  With a 60 s budget the p = 3-4 problems spend everything in builds (64 of 67 s, 95 of 97 s).

## 2. Variants (surrogate: 12 SRBench problems capped at fbadc8b, noise 0, hard cap 60 s, fit budget 52 s, 4 processes)
| variant | capped | median s | R2>.999 | solved | what |
|---|---|---|---|---|---|
| budget (base for all) | 4 | 58.0 | 4 | 2 | wall-clock budget in fast() / bench fit, checked once per sweep |
| fitfast | 3 | 54.9 | 5 | 3 | jac: one tree evaluation per constant; f / jac share the design; LM in 4 chunks of 10 (len(v)+1), a chunk ending rank-deficient ends the fit |
| libmemo | 2 | 54.1 | 6 | 6 | library memoised on X: the lognormal model reuses the normal model's pool |
| rows | 0 | 53.6 | 8 | 7 | pool screen and library grids read <= 300 evenly spaced rows (exact scores: all rows); residual screen as one matrix product |
| combo = fitfast + libmemo + rows (= `speed`) | 0 | 52.5 | 9 | 7 | |
| starts (on combo) | 0 | 52.5 | 9 | 7 | stop the 4 starts once two agree to 1e-6: +13 % states scored, same counts; in the fit statistics a later start then still wins in 0-5 % of states. Neutral and it touches the target: not adopted |

Fit-level replay (500 recorded fits x 4 problems, same starts; time of the base fit -> variant; lev change among fits finite in both):
| fit variant | time (s) | finite -> -inf | better > .01 | worse > .01 | verdict |
|---|---|---|---|---|---|
| base | 11.6 / 22.5 / 18.7 / 12.0 | | | | |
| own-tree jac + shared design | 11.7 / 14.5 / 16.0 / 12.4 | 0-1 | 0-2 % | 0-4 % | kept (in fitfast) |
| + LM chunks of 10, rank check | 6.7 / 10.5 / 10.3 / 10.9 | 5-24 of ~550 | 5-19 % | 0.2-0.9 % | kept (fitfast): LM restarts reach better optima |
| + chunks of 5 | 6.4 / 12.4 / 11.4 / 10.9 | 5-26 | 5-22 % | 0.2-1.3 % | no gain over 10 |
| + two-strike rank rule | 8.0 / 13.0 / 13.0 / 11.1 | 3-23 | same | same | loser: slower, same losses |
| + stop when a chunk gains < 1e-3 (1e-2) nats | 5.9 / 10.9 / 10.4 / 8.9 | same | same | same | no gain: dropped |
| max_nfev 10 (len(v)+1), no chunks | 3.8 / 6.1 / 6.9 / 7.0 | 1-5 | 0 % | 11-29 % (> 1 nat: 1.5-18 %) | loser: unconverged scores |
| variable projection (LM over constants only, Kaufman jac) | 4.7 / 9.3 / 10.0 / 10.4 | 34-63 | 1-13 % | 1-16 % | loser: many fits lost or worse by > 1 nat |
Library: one memo of sub-tree variants shared across trees: 11.2 -> 9.5 s, identical output; loser (15 % for 4 lines).
Not pursued: gating `deep` (it is < 9 % of the time); numba / jax (the remaining time is LM iterations and Python tree dispatch, not array arithmetic).

Fit-level replay on rand-bench DEV draws 9, 10, 18, 35 (400 fits each): fitfast 1.8 / 5.5 / 4.0 / 7.5 s -> 0.9 / 3.4 / 3.3 / 3.4 s, better > .01 nats 0-10 %, worse 0-3 %.
ftol 1e-6 (xtol, gtol 1e-9) on top: 0.9 / 3.1 / 2.4 / 2.0 s but worse > .01 nats in 2-10 % of fits: loser.

## 3. Surrogate checks of combo
- sanity (80): 80 / 80 passed, 80 exact, the same MAP as fbadc8b in all 80.
- rand-bench DEV seeds 0-39 (`rand`, 200 s per draw, no lasso baselines, 4 processes): fbadc8b 12 timeouts, strict 11, numeric 18; combo 12 timeouts, strict 10, numeric 17.
  Same MAP in 26 of the 27 draws both finish (seed 18, NB noise: combo's MAP is 4.4 nats lower). Seed 5 (N = 1000, p = 100) finishes only with combo, seed 10 (N = 1000, p = 2, t3)
  only with fbadc8b (alone it takes 84 s there and 152 s with combo: the chains take a different path and 1.7x the states, not slower fits). Time on the 27 common draws: 1221 -> 1067 s.
- The 12 timeouts are p >= 50 or Poisson fits. p >= 50: MINPACK's own QR over all 1 + K + n parameters on the greedy path (K up to 80) is 56 of 94 s of LM time; Poisson: every fit is LM
  (~130 Jacobians per fit). Neither is fixed here (see future work).

## 4. Final code = combo (`speed`, 499 lines: graph_eml.py 401 + bench_unified.py 98)
1. `fit`: the Jacobian evaluates one tree per free constant (was: every free-constant tree per constant); f and jac share the design at a point;
   LM runs in 4 chunks of 10 (len(v) + 1) evaluations and a chunk that ends rank-deficient ends the fit. Same optimum definition, same Laplace charge, same 4 starts.
2. `library` memoised on X (lru_cache, 4 entries): the lognormal model of a data set reuses the normal model's pool.
3. Pool screen and library grids read <= ROWS = 300 evenly spaced rows; the selected <= 900 columns, their Grams and every exact score use all rows.
   For N <= 300 nothing changes (sanity: 80 / 80 identical MAPs; classic N = 300: 235 / 240 identical MAPs, the 5 others from LM round-off).
4. `budget=` seconds in `graph_eml.fast` and `bench_unified.fit` (default: none). Checked once per sweep; a pool build is not interrupted
   (overrun seen: up to 15 s at budget 105). With a budget the result depends on the machine; without it nothing changes.
5. (withdrawn) deepmem. The deep move is fbadc8b's code again; see §6b.

## 5. Results against fbadc8b and 473bdb0 (same machine, 4 processes, 1 thread each)
SRBench, the 54 problems of notes/srbench.md, noise 0, seed 0, hard cap 120 s (+5), rows `results/speed/srb54_*.jsonl`:
| | 473bdb0 | fbadc8b | speed | speed, budget = 105 |
|---|---|---|---|---|
| capped (no result) | 11 | 29 | 14 | 0 |
| median secs (capped = 120) | 63.3 | 120.0 | 65.8 | 64.5 |
| mean secs (capped = 120) | 68.7 | 90.0 | 69.8 | 64.2 |
| R2 > .999 | 33 (.61) | 25 (.46) | 36 (.67) | 46 (.85) |
| exact solution (strict SRBench check) | 19 (.35) | 18 (.33) | 25 (.46) | 30 (.56) |
| R2 > .999 by p <= 2 / 3 / >= 4 (n = 18 / 13 / 23) | 18 / 9 / 6 | 16 / 8 / 1 | 18 / 12 / 6 | 18 / 13 / 15 |
| exact by p <= 2 / 3 / >= 4 | 10 / 6 / 3 | 13 / 5 / 0 | 12 / 9 / 4 | 12 / 10 / 8 |
| headline lines | 499 | 500 | 499 | 499 |
The fbadc8b rerun reproduces the srbench runner's numbers (29 capped, .46). One budget run took 120.5 s: use budget = 100 for a 120 s cap.
On the 25 problems both fbadc8b and speed finish: 21 identical MAPs, time 1380 -> 860 s (median ratio 1.55), exact 18 vs 17, R2 > .999 25 vs 25, median bits 24.7 vs 25.2.
The 4 different MAPs are search differences, not score differences: speed scores fbadc8b's MAP structures identically (predprey1 120.013, bacres2 183.417, every start),
both run the same 40 sweeps, and the chains diverge after LM round-off. speed's MAP is lower in 3 (bacres2 -5.7, predprey1 -24.8, I_30_3 -2.7 nats) and higher in 1 (predprey2 +1.8);
predprey1 loses its exact solution. Mixing of the expanded stage is unchanged (and is the weak part).

Other suites (recovery from the committed rows of each code version; times are same-machine reruns of fbadc8b and speed, sum of both noise fits):
| suite | 473bdb0 | fbadc8b | speed | secs fbadc8b -> speed (median per run) |
|---|---|---|---|---|
| sanity (80) | 80 passed | 80 | 80, 80 / 80 same MAP | 17.3 -> 16.0 (sum 1571 -> 1458) |
| classic (240) | 207 | 212 (rule 209) | 212 (rule 209), 235 / 240 same MAP, none gained or lost | 43.5 -> 37.8 on every 4th run (60; sum 2985 -> 2575) |
| odd (16) | 14 | 15 | 15, 12 / 16 same MAP: gains exp(.5x1)+x2x3 seed 1, loses ln(x1)*x2 seed 0 | 77.0 -> 94.6 (sum 2502 -> 1748) |
Parsimony: classic mean bits 21.19 -> 21.17, K 1.39 -> 1.39; sanity identical. Calibration: 90 % Laplace intervals cover the noiseless-refit constants in
.958 (547) -> .958 (547) on classic, .887 (380) -> .887 (380) on sanity, 1.000 (58) -> 1.000 (59) on odd. MAP mass .786 -> .790, chains agree .646 -> .631 (classic).
The odd loss (N = 1000, so the screen reads 300 rows) is a search miss: speed's MAP is `inv(mul(ln(x1), x2)) + mul(ln(x1), x2)`, 9.7 nats below the true single root.

Where the speed-up is and is not: it is large where fits carry many free constants and N > 300 with two noise models (SRBench: 1.55x on finished problems, cap count 29 -> 14);
it is small on classic (1.16x), sanity (1.08x) and rand-bench DEV (1.14x on the 27 common draws), where closed-form scores and N <= 300 dominate.

## 6. Ablation and chain-seed check (after the promote runs; rows `results/speed/ablation/`)
Leave-one-out on the 12 surrogate problems, hard cap 120 s, no budget argument:
| variant | capped | median s | R2>.999 | solved | lines |
|---|---|---|---|---|---|
| fbadc8b | 12 | 120.0 | 0 | 0 | 500 |
| speed (all parts) | 3 | 99.0 | 6 | 5 | 499 |
| speed without LM chunks (own-tree jac kept) | 9 | 120.0 | 3 | 3 | -2 |
| speed without the library memo | 5 | 114.3 | 5 | 4 | -2 |
| speed without the 300-row screen | 4 | 116.3 | 7 | 6 | -1 |
Chain seeds 0-4 on fixed data (SRBench noise 0; no cap; 7 problems that finish in < 90 s), fbadc8b vs speed:
| problem | solved | runs reaching the best lp seen | mean lp | mean bits | median s |
|---|---|---|---|---|---|
| strogatz_predprey1 | 5 -> 2 | 2 -> 1 | 84.60 -> 76.49 | 47.5 -> 51.6 | 62 -> 48 |
| strogatz_predprey2 | 5 -> 3 | 0 -> 1 | 243.14 -> 238.51 | 43.7 -> 47.3 | 46 -> 39 |
| strogatz_bacres2 | 0 -> 0 | 2 -> 1 | 166.70 -> 165.57 | 23.5 -> 25.6 | 49 -> 38 |
| barmag1, glider2, vdp1, feynman_I_12_5 | 5 -> 5 each | 5 -> 5 each | identical | identical | 46 -> 31, 25 -> 18, 39 -> 21, 47 -> 20 |
| total | 30 / 35 -> 25 / 35 | 24 -> 23 | | | |
So the predprey1 loss is real, not luck: on the three problems where the chains do not mix, speed recovers less and its MAPs are longer.
Cause, isolated on predprey1 (5 seeds): own-tree jac alone 4 / 5 solved with fbadc8b's MAPs in seeds 0, 1, 2, 4; LM chunks without the rank abort 2 / 5 with exactly speed's MAPs;
so it is the LM restart between chunks (it moves 5-19 % of fits to another, usually higher, optimum; the scores of the true structures are unchanged), not the abort, the memo or the rows.
A restart with a small step bound (leastsq factor 0.1 after the first chunk): 2 / 5, no better: loser.
Verdict per part:
- own-tree jac + shared design: no measurable change of results, small gain. Keep.
- library memo: 2 lines, results identical by construction, 5 -> 3 capped. Keep.
- budget argument: 0 lines, off by default. Keep.
- deep memo bound: withdrawn, it made memory worse (§6b).
- LM chunks: the main gain (9 -> 3 capped) and the only part that costs recovery (30 -> 25 of 35 chain-seed runs; SRBench 54 total still 18 -> 25 solved because 15 more problems finish).
  It trades exact recovery on hard-mixing problems for finishing at all. Not a free win: the owner's rule (recovery must not get worse) is broken on predprey1 / predprey2.
- 300-row screen: ~15 % time at 120 s (median 116 -> 99 s), counts 4 / 7 / 6 without vs 3 / 6 / 5 with; it changes the pool for N > 300 (one odd-suite loss). Earns its line only under a tight budget.

## 6b. p >= 50 on fresh DEV draws (24 seeds of 1000-1064 with p >= 50, 300 s, 4.5 GB address space, 4 processes)
Rows `results/speed/p50/`.

| code | finished | timeout | MemoryError | rule strict | rule numeric |
|---|---|---|---|---|---|
| fbadc8b | 17 | 6 | 1 | 11 | 12 |
| speed with the gm bound min(300, 3e4 / len(T0)) (pushed as 9cc5312) | 14 | 3 | 7 | 9 | 9 |

14 / 14 common MAPs identical, their time 922 -> 637 s. Three draws only fbadc8b finished (1004, 1008, 1064). So the bound was a loser:
clearing `gm` more often does not free memory, because each cached deep `table` (lru_cache 256) keeps its context arrays alive (~800 MB per table at p = 100; RSS 4.3 GB with 5 tables).
The MemoryError is in fbadc8b too (same place: deep -> table -> add -> dfast); a faster fit just reaches the deep move inside 300 s more often.

Retries on the 8 draws that crashed or were lost (1000 1002 1004 1008 1032 1054 1063 1064):

| variant | MemoryError | finished | note |
|---|---|---|---|
| table cache 16 + gm bound | 6 of 8 | | loser |
| tables keep context trees only + table cache 8 + gm bound 1e5 / len(T0) (`speed_patches/deepmem2_trees_only.patch`, 0 lines) | 0 of 8 | 1 of 8 at 4 processes (1064) | RSS flat at 2.7-2.8 GB; 1004 takes 154 s vs 99 s (2 processes), same MAP; times out where fbadc8b finishes 1004 and 1008 |
| fbadc8b's deep code inside speed (= committed) | 2 of 6 run (1000, 1008) | 2 of 6 (1002, 1004 in 202 s vs 208 s) | 1002 is a timeout at fbadc8b |
| committed + library cache 1 instead of 4 | 0 of 2 (1000, 1008) | 0 of 2 (timeouts) | undecided |

Verdict: no variant is better than fbadc8b on both memory and time at p = 100. Committed: fbadc8b's deep code unchanged. The trees-only patch is a trade
(no MemoryError, ~1.5x slower deep move at p = 100) and is left out. p >= 50 memory is an open problem of the deep move, not solved here. Runs at this edge vary with machine load.

## 8. Head of `speed` = the result-neutral subset (3ace035, 499 lines: graph_eml.py 401 + bench_unified.py 98)
Base 7f6ec0d. Parts: (a) f and jac share the design at a point; (b) a Jacobian column re-evaluates its own tree only, then the same `D @ c` as 7f6ec0d;
(c) `library` memoised on X, 2 entries (one data set uses two keys: LIN and expanded level); (d) `budget=` seconds, off by default.
LM call, pool screen and deep move are 7f6ec0d's. Left out, as patches: `lmchunks.patch` (the main speed gain, costs recovery, §6), `rows.patch` (marginal, §6), `deepmem2_trees_only.patch` (§6b).
Loser on the way: Jacobian column as c_k * (column difference). Not neutral: round-off moved 2 of 15 chain-seed runs (predprey2 seed 3 lost, 250.76 -> 229.32).

Results against 7f6ec0d (rows `results/speed/subset/`; the container was replaced before these runs, so every timing here is a pair rerun on the new machine):

| check | 7f6ec0d | subset | identical MAP and lp |
|---|---|---|---|
| sanity (80) passed | 80 | 80 | 80 / 80, coverage .887 = .887 |
| odd (16) recovered | 15 | 15 | 16 / 16 |
| chain seeds 0-4: predprey1 / predprey2 / bacres2 solved | 5 / 5 / 0 | 5 / 5 / 0 | 15 / 15 |
| classic seed 0 (80) recovered / rule | 72 / 71 | 72 / 71 | 80 / 80 |
| SRBench-54, 120 s cap: capped / median s / R2>.999 / solved | 29 / 120.0 / 25 / 18 (fbadc8b rows, old machine) | 29 / 120.0 / 25 / 18 | 21 / 21 of those both finish here |
| SRBench-54, budget=100 | - | 0 / 100.6 (max 117.3) / 43 / 31 | 23 / 25 same MAP as without budget, no solved lost |

Time: SRBench, 21 problems both finish, 4 processes: 1159 -> 1041 s (1.11x; per problem median 1.17x, range 0.88-1.32). Under that load 7f6ec0d capped 4 of the 25 problems the subset finishes (109-122 s).
Classic seed 0, whole-run wall time (data + both noise fits; `tools_speed/tsuite.py`), both codes side by side, 2 processes each:

| | wall median s | sum s | finished <= 60 s | <= 120 s | rule-recovered and <= 60 s | <= 120 s |
|---|---|---|---|---|---|---|
| 7f6ec0d | 38.0 | 3408 | 62 | 79 | 56 | 70 |
| subset | 35.6 | 3104 | 67 | 79 | 60 | 70 |

All seeds, stopped by the coordinator at 218 of 240 pairs: 218 / 218 identical MAP and lp; 7f6ec0d median 35.8 s, <= 60 s 170, <= 120 s 213, rule-recovered and <= 60 s 154, <= 120 s 191;
subset median 31.1 s, <= 60 s 186, <= 120 s 216, rule-recovered and <= 60 s 169, <= 120 s 194.

Library cache and memory at p = 100 (rand DEV 1004, full run, peak RSS, `tools_speed/rss.py`): 7f6ec0d 2469 MB; cache 1 / 2 / 4: 2496 / 2495 / 2495 MB. +1 % at any size.

Verdict: identical results everywhere checked, ~1.1x faster. It does not change the SRBench cap count; only the budget argument (or LM chunks, at a recovery cost) does.

## 9. Always an answer: deadline and memory limit (graph_eml.py 402 + bench_unified.py 98 = 500 lines)
- Time: `fast(..., budget=)` sets one deadline on the model. After it `Model.state` fits nothing new (the constant model excepted; an unscored structure is a -inf state, not cached),
  moves and later pool builds are skipped, so every loop drains and the best scored state is returned. `bench_unified.fit`: half the budget for the first noise model, the rest for the second.
- Memory: `max_gb=8`. The deep table's bytes are planned before allocation (250 B per label): a table over max_gb / 16 is not built (no deep proposal at that state),
  the table cache is bounded at max_gb / 2 (was 256 tables), the grow() memo at max_gb / 8 (and 300 entries), tables keep the context trees, not their columns.
- Without a budget the results are those of 7f6ec0d: sanity 80 / 80 identical MAP and lp, predprey1 / predprey2 chain seeds 10 / 10 identical.
- Loser on the way: `[state] * (numpy bool)` crashed every second noise fit under a budget (7 of 31 runs); fixed with int().

Step 1, the 31 v2 runs without an answer at 120 s in results/grid_mae.jsonl (branch grid-mae), `tools_speed/anytime.py`, host factor 1.37, budget = 0.92 x 120 reference seconds, 4 in parallel, 9 GB address space.
Rows `results/speed/anytime/noanswer31_ref120.jsonl`. Scores relative to the training median, capped at 1, as notes/grid_mae.md; exact = bench_unified.check at 1e-6 on the in-range points.

| suite | n | answers | exact | mean MSE in | MSE ex | MAE in | MAE ex |
|---|---|---|---|---|---|---|---|
| random | 21 | 21 | 10 | .052 | .053 | .084 | .091 |
| odd | 4 | 4 | 4 | .000 | .000 | .006 | .007 |
| fair_term | 3 | 3 | 0 | .010 | .659 | .093 | .721 |
| autofe | 2 | 2 | 2 | .000 | .000 | .003 | .006 |
| new_forms | 1 | 1 | 0 | .010 | .007 | .068 | .083 |

Longest run 116.6 reference seconds; peak RSS 6.0 GB (rand 104). One answer is not finite in range: rand 98, a ln of a negative argument inside the training box (scores 1; MSE ex 18).

Non-finite predictions. Classic "centripetal m v^2/r|0.01" seed 0: MAP cos(exp(inv((-1 + ln(x3))))) + mul(div(sq(x2), x3), x1) (lognormal); the junk term has a pole at x3 = e inside the box,
exp overflows next to it, cos(inf) = nan at 2 of 2000 in-range points.
Losers: (a) nan_to_num in `bench_unified.pred` (725b073): taken out again on the coordinator's word; it silently predicts with another formula than the reported one and rivals' non-finite predictions count as 1.
(b) no weight for a formula not finite on 256 uniform points of the box: does not catch a thin pole (2 of 2000 points).
In test: interval arithmetic over the graph on the box of the training inputs (`tools_speed/boxcheck.py`): argument of ln / sqrt > 0, no zero in a denominator, exp argument < 700. It flags the centripetal MAP (inv).

Budget split between the two noise models, losers (dropped on the coordinator's word: the half / half split loses none of the 37 right runs that took 55-120 s, measured by another session at 0de6748):
- resume by replay, reusing the fits of the cut pass: exact (same MAP, lp, logZ, visited set) but a replay costs ~30 % of the original time (101 s run: replay 31 s).
- turns of budget / 16 with pausable generators (`speed_patches/split_by_turns.patch`, +13 lines): smoke-tested only, no measured gain.

## 9b. Finite on the box of the training inputs (c1678ad, 1281226)

`box(e, lo, hi, th)`: interval of a tree over the box of the inputs; None if ln of <= 0, sqrt of < 0, a zero in a denominator, or exp > 700. sin / cos use their exact range.
Stored rule MAPs (constants refit): correct MAPs rejected 0 of 461 (classic 209, random 42, new_forms 163, fair_term 47). With sin / cos = [-1, 1] it rejected 7 correct Snell MAPs (loser).
Loser: a probe of 256 uniform points in the box misses thin poles (centripetal: 2 of 2000 points).

In the score (fit returns -inf), against no condition (`results/speed/box/`):
| check | result |
|---|---|
| sanity (80) | 80 same MAP, 80 recovered |
| classic seed 0 (80) | recovered 72 = 72, rule 71 = 71; 2 MAPs changed (centripetal 0.01 pole-free, still wrong) |
| chain seeds 0-9, predprey1 / predprey2 / bacres2 (30) | solved 15 -> 14; 16 same MAP; lp lower 7, higher 7; time 1319 -> 1475 s |
| same 30, condition only when answer and logZ are taken | solved 15 -> 15; 29 same MAP; 1 lp lower (its MAP had a pole); time 1349 s |

The condition in the score changes the path in about half of these runs, in both directions (the formulas lost are finite on the box themselves; pole states were stepping stones).

Decision (coordinator): selection only (3964542). The posterior is conditioned on "finite on the box of the training inputs"; the sampler visits the wider space, and answer, logZ and mass use only the finite set. `Model.finite()` is the one place; `bench_unified.fit1` asserts the reported equation is finite.
Verified: sanity 80 / 80 same MAP and lp, 80 recovered; classic seed 0: 80 / 80 same generating-noise MAP, recovered 72 = 72, rule 71 = 71, one rule MAP changed (centripetal 0.01 seed 0: the MAP with the pole at x3 = e is replaced by a pole-free one, 0 non-finite of 2000 points, relative MSE 2e-4, still not exact). `results/speed/box/selection_*.jsonl`.

## 9c. 600 s and p > n

The 31 former no-answer runs at 600 s reference (0de6748): 31 / 31 answers, 18 exact (120 s: 16), longest 557.9 s, peak RSS 7.3 GB. 7 runs had to be repeated two at a time: four fits of up to 7 GB side by side were killed by the 15 GB container (the batch runner now sets max_gb = total / fits).
p > n (`tools_speed/big_p.py`, c1678ad, max_gb 6, `results/speed/bigp/`): no failure, at most 328 MB, all stop on their own within 55 reference seconds (120 and 600 s give the same answer).
| data | answer | MSE | MAE |
|---|---|---|---|
| core_linear n100 p500 s5 unequal variance, seed 700242 | exp(c x292) + ln(c + exp(x128)) + 4 linear terms: wrong, and non-finite on new rows outside the training box | 1 | 1 |
| 1 + x4 - x8 + 1.5 exp(.8 x12), n 200, p 500 | right terms | .0033 | .065 |
| same, p 1000 | right terms | .0068 | .090 |

p = 1000 series, combined version d0c08b9 (`tools_speed/p1000.py`, X ~ U(.5, 3), SNR 5, seeds 760,000-760,009, budget 600 reference s, 4 at a time):
no failure, no non-finite answer, at most 529 MB, every run stops on its own within 63 reference s. Exact: N = 100: 0 of 10 (mean MSE .148, MAE .346); N = 200: 2 of 10 (.056, .212).
| truth | N | exact | MSE | MAE | ref s | answer |
|---|---|---|---|---|---|---|
| 1 + x4 - x8 + 2 x12 x20 | 100 | no | 0.058 | 0.248 | 14 | mul(x12, x20) + x8 |
| 1 + x4 - x8 + 2 x12 x20 | 200 | no | 0.033 | 0.203 | 4 | mul(x12, x20) + x8 |
| x4 + x8 - x30 + 3 x12 / x20 | 100 | no | 0.256 | 0.542 | 17 | exp: x12 + x20 |
| x4 + x8 - x30 + 3 x12 / x20 | 200 | no | 0.241 | 0.537 | 40 | exp: x12 + x20 |
| 1 + x4 - x8 + 1.5 exp(.8 x12) | 100 | no | 0.062 | 0.251 | 2 | exp: x12 |
| 1 + x4 - x8 + 1.5 exp(.8 x12) | 200 | no | 0.063 | 0.251 | 12 | exp: x12 |
| x4 - x8 + 4 sqrt(x12) | 100 | no | 0.012 | 0.108 | 16 | x12 + x4 + x8 |
| x4 - x8 + 4 sqrt(x12) | 200 | no | 0.014 | 0.116 | 36 | x12 + x4 + x8 |
| x4 + x8 + 2 sin(2 x12) | 100 | no | 0.430 | 0.650 | 3 | exp: x12 |
| x4 + x8 + 2 sin(2 x12) | 200 | yes | 0.002 | 0.047 | 48 | sin(c*x12) + x4 + x8 |
| x4 - x8 + x12 x20 x33 | 100 | no | 0.115 | 0.373 | 12 | exp: mul(x20, x33) + x12 |
| x4 - x8 + x12 x20 x33 | 200 | no | 0.119 | 0.365 | 17 | exp: mul(x12, x33) + x20 |
| 1 + x4 + 6 x12 / (1 + x20) | 100 | no | 0.026 | 0.166 | 34 | mul(x12, x20) + x12 + x4 |
| 1 + x4 + 6 x12 / (1 + x20) | 200 | no | 0.030 | 0.180 | 47 | mul(x12, x20) + x12 + x4 |
| x4 - x8 + x30 + 5 exp(-x12) | 100 | no | 0.033 | 0.180 | 21 | x12 + x30 + x4 + x8 |
| x4 - x8 + x30 + 5 exp(-x12) | 200 | no | 0.027 | 0.175 | 26 | x12 + x30 + x4 + x8 |
| x4 - x8 + x12^2 | 100 | no | 0.128 | 0.348 | 6 | x12 + x8 |
| x4 - x8 + x12^2 | 200 | no | 0.031 | 0.181 | 16 | x12 + x4 + x8 |
| x4 - x8 + 2 x12 sin(2 x20) | 100 | no | 0.363 | 0.593 | 2 | x20 |
| x4 - x8 + 2 x12 sin(2 x20) | 200 | yes | 0.004 | 0.064 | 62 | mul(cos((c + c*x20)), x12) + x4 + x8 |
Scores of the truth against the answer (N = 200): x12 x20 case: truth -445.57 < answer -444.02 (x4 is not worth its prior at p = 1000); exp case: truth -465.72 < answer -464.89; x12^2 case: truth -363.57 > answer -371.44, so that one is the search stopping early.

Truth against answer for all 20 sets, same model, no search (`tools_speed/p1000_truth.py`; "prior" = the answer scores higher than the truth, so it is not learnable with this prior at this N and noise):
| truth | N | verdict | truth - answer (nats) | true inputs found | false inputs |
|---|---|---|---|---|---|
| 1 + x4 - x8 + 2 x12 x20 | 100 | prior | -8.5 | 3 of 4 | 0 |
| 1 + x4 - x8 + 2 x12 x20 | 200 | prior | -1.6 | 3 of 4 | 0 |
| x4 + x8 - x30 + 3 x12 / x20 | 100 | search | +4.9 | 2 of 5 | 0 |
| x4 + x8 - x30 + 3 x12 / x20 | 200 | search | +32.1 | 2 of 5 | 0 |
| 1 + x4 - x8 + 1.5 exp(.8 x12) | 100 | prior | -17.6 | 1 of 3 | 0 |
| 1 + x4 - x8 + 1.5 exp(.8 x12) | 200 | prior | -0.8 | 1 of 3 | 0 |
| x4 - x8 + 4 sqrt(x12) | 100 | search | +0.6 | 3 of 3 | 0 |
| x4 - x8 + 4 sqrt(x12) | 200 | search | +2.0 | 3 of 3 | 0 |
| x4 + x8 + 2 sin(2 x12) | 100 | search | +7.8 | 1 of 3 | 0 |
| x4 + x8 + 2 sin(2 x12) | 200 | found | -0.0 | 3 of 3 | 0 |
| x4 - x8 + x12 x20 x33 | 100 | prior | -9.8 | 3 of 5 | 0 |
| x4 - x8 + x12 x20 x33 | 200 | search | +19.6 | 3 of 5 | 0 |
| 1 + x4 + 6 x12 / (1 + x20) | 100 | search | +5.1 | 3 of 3 | 0 |
| 1 + x4 + 6 x12 / (1 + x20) | 200 | search | +13.6 | 3 of 3 | 0 |
| x4 - x8 + x30 + 5 exp(-x12) | 100 | prior | -2.3 | 4 of 4 | 0 |
| x4 - x8 + x30 + 5 exp(-x12) | 200 | search | +2.3 | 4 of 4 | 0 |
| x4 - x8 + x12^2 | 100 | prior | -3.0 | 2 of 3 | 0 |
| x4 - x8 + x12^2 | 200 | search | +7.9 | 3 of 3 | 0 |
| x4 - x8 + 2 x12 sin(2 x20) | 100 | search | +6.6 | 1 of 4 | 0 |
| x4 - x8 + 2 x12 sin(2 x20) | 200 | found | +5.8 | 4 of 4 | 0 |
N = 100: 5 search, 5 prior; true inputs found 23 of 37. N = 200: 2 found, 6 search, 2 prior; 29 of 37. False inputs: 0 in all 20 answers.
Data for other methods: `import p1000; X, y, Xt, yt, ft, truth = p1000.data(k, n)` (k 0-9, n 100 | 200); checksums `results/speed/bigp/p1000_data.sha256` (the arrays are 350 MB, so they are not stored).

More search on the 11 search misses (`tools_speed/p1000_more.py`: existing parameters set from outside, normal noise model only, budget 600 reference s; `results/speed/bigp/p1000_more_search.jsonl`):
| variant | runs | exact | score >= truth | median ref s | longest | mean MSE |
|---|---|---|---|---|---|---|
| base | 11 | 0 | 0 | 13 | 26 | 0.141 |
| seed1 | 11 | 0 | 0 | 14 | 27 | 0.141 |
| seed2 | 11 | 0 | 0 | 14 | 27 | 0.141 |
| seed3 | 11 | 1 | 1 | 13 | 40 | 0.120 |
| chains16 | 11 | 1 | 1 | 18 | 167 | 0.120 |
| expand | 11 | 3 | 8 | 32 | 54 | 0.036 |
| nostop | 11 | 2 | 5 | 96 | 161 | 0.054 |
| nostop200 | 11 | 2 | 5 | 324 | 389 | 0.054 |
| nostop16 | 10 | 2 | 5 | 552 | 552 | 0.056 |
In all 11 base runs the expanded stage never ran (no deeper state beat the shallow MAP by T_BF = 3 nats in the 30-root check). expand = T_BF = -inf, early stop as usual: 8 of 11 reach a score >= the truth's within 54 s (3 exact; 5 end on a form that scores above the truth, e.g. ln(x12) for sqrt and exp(-x12), so those are "prior" cases once searched). Other chain seeds and 16 chains: 1 of 11. Early stop off on top of the forced expansion is worse than expand alone (5 of 11) and 2-10 times slower. One nostop16 run was killed by the container (the driver did not pass max_gb; 16 chains reached 5.5 GB).

Regression move, frozen commit f258d6a (branch synthesis), the same 20 sets, 600 reference s, measurement only (`results/speed/bigp/p1000_synthesis_f258d6a*.jsonl`):
| N | exact | search | prior | true inputs | false inputs | mean MSE | mean MAE | longest ref s | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| 100, combined d0c08b9 | 0 | 5 | 5 | 23 of 37 | 0 | .148 | .346 | 34 | 506 |
| 100, f258d6a | 1 | 2 | 7 | 27 of 37 | 0 | .065 | .235 | 61 | 413 |
| 200, combined d0c08b9 | 2 | 6 | 2 | 29 of 37 | 0 | .056 | .212 | 62 | 529 |
| 200, f258d6a | 5 | 0 | 5 | 35 of 37 | 0 | .010 | .096 | 169 | 442 |
Left as search with f258d6a: 6 x12 / (1 + x20) and x12 sin(2 x20) at N = 100.

## 9d. SRBench-54 clean at 600 s reference, combined version (search-additive d0c08b9)

Budget .92 x 600 x 1.37 s, 8 GB, 4 at a time; rows with full equations: `results/speed/srb54_combined_d0c08b9_ref600.jsonl`. Solved = symbolic match and r2_clean > .9999.
v2 30 of 54 (PySR 600 s: 39); both 27; v2 only 3 (III.10.19, I.6.2b, barmag1); PySR only 12. (The stored `solved` flags give 31: feynman_test_1 is a false pass of the SRBench check, found by the audit: rounding turns 1 / 149551 into 0, so the difference simplifies to 0.) No run without an answer, none non-finite; R2 > .999: 46; median 93 reference s, longest 552, 4 runs over 500 s; peak RSS 2.4 GB.
PySR solves, v2 does not:
| problem | v2 after (ref s) | r2 | cause |
|---|---|---|---|
| II.6.15b sin cos / r^3 | 459 | .940 | search: K = 14 junk terms, the one product term not found |
| I.12.11 q (Ef + B v sin) | 276 | .993 | search: K = 21, stops on its own |
| I.44.4 n kb T ln(V2 / V1) | 181 | .972 | search: has ln(x4 / x5) times single inputs, not the 4-way product |
| I.50.26 x1 (cos + a cos^2) | 376 | .989 | search: K = 12 |
| test_18 | 552 | .986 | search, and the only one of these near the time limit |
| I.24.6 m x^2 (w^2 + w0^2) / 4 | 208 | .99999 | form: log link with sq(x3 / x2) in place of ln(1 + (x3 / x2)^2), close but not equal |
| I.30.3 sin^2(n t / 2) / sin^2(t / 2) | 299 | 1.000000 | fit is exact up to r2 = 1; (1 - cos(n t)) / (c - cos t) with a free c ~ 1: constant not snapped, symbolic check fails |
| bacres1, bacres2 x y / (.5 x^2 + 1) | 12, 37 | .99998, .99996 | prior / score: div(x2, c + x1) is shorter and nearly as good on this range; stops in 12-37 s |
| predprey1 | 58 | .9996 | search: seed-dependent (6 of 10 chain seeds solve it) |
| shearflow1 cos x cot y | 41 | .9996 | grammar: no tan / cot; needs div(cos, sin) inside a product |
| test_1 Rutherford 1 / sin^4(t / 2) | - | .99999 | form: log link with sqrt(t) + t in place of -4 ln sin(t / 2); off by up to 1.2 % |
Only test_18 is limited by time; the others stop on their own with the wrong structure.

## 9e. SRBench at 120 s: what Operon has right and the combined version has not (diagnosis, no fix)

Lists from the audit (grid-audit `results/audit_rows.jsonl` method combined = d0c08b9, `audit_operon_srb.jsonl` pick_right): 12 problems clean, 14 at 1 % noise, 17 different laws.
Per problem (`tools_speed/srb_truth.py`, rows `results/speed/srb_operon_only_merged_c65240f.jsonl`): (1) the merged version c65240f, budget .92 x 120 x 1.37 s, data and split of origin/srbench `srbench.load(name, noise, 0)`, 4 at a time;
(2) the true law entered by hand as roots of our grammar and scored in the same model object as the answer (same data, the answer's noise model), constants fitted from the model's fixed starts and from the true values; the better counts.
Every entered law reproduces the noiseless test target (relative error <= 6e-15 clean, <= 6e-3 at 1 % noise). found = SRBench's check and r2_clean > .9999, or the answer scores exactly as the truth structure (SRBench's check fails on such answers at 1 % noise and on log(V1 / V2) forms).

clean (12): found 7, search 3, prior 2

| problem | verdict | truth - answer (nats) | of it evidence | of it price | stops after (ref s) | noise model | roots answer / truth | r2 clean | the answer has |
|---|---|---|---|---|---|---|---|---|---|
| III_14_14 | found |  |  |  | 111 | lognormal | 2 / 2 | 1.00000 | the law |
| II_6_15b | found |  |  |  | 112 | normal | 1 / 1 | 1.00000 | the law |
| I_12_11 | found |  |  |  | 56 | normal | 2 / 2 | 1.00000 | the law |
| I_44_4 | found |  |  |  | 39 | normal | 1 / 1 | 1.00000 | the law |
| predprey1 | found |  |  |  | 83 | normal | 3 / 3 | 1.00000 | the law |
| I_24_6 | found |  |  |  | 110 | lognormal | 1 / 2 | 1.00000 | the law |
| bacres2 | found |  |  |  | 111 | normal | 1 / 1 | 1.00000 | the law |
| I_50_26 | search | +1312.6 | +1286.2 | +26.4 | 110 | normal | 8 / 2 | 0.97134 | `exp: cos(mul(x2, x3)) + cos((1 + cos(mul(x2, x3)))) + ln(add(mul(x2, x` |
| shearflow1 | search | +540.0 | +536.2 | +3.8 | 46 | normal | 2 / 1 | 0.94171 | `cos(sin((c + x2))) + cube(ln((c + sq(x2))))` |
| test_1 | search | +316.6 | +324.7 | -8.1 | 111 | lognormal | 8 / 1 | 0.99561 | `exp: div(x2, x6) + div(x6, x2) + exp(c*x4) + exp(c*x7) + ln(x5) + x1 +` |
| bacres1 | prior | -8.3 | +0.6 | -8.9 | 52 | normal | 2 / 2 | 0.99998 | `div(x2, (c + x1)) + x1` |
| test_18 | prior | -34.8 | +11.2 | -45.9 | 111 | lognormal | 2 / 2 | 1.00000 | `div(div(mul(sq(x5), x2), x1), cube(x3)) + mul(inv(x1), mul(add(add(add` |

1 % noise (14): found 4, found* 1, nearly 1, search 4, prior 4

| problem | verdict | truth - answer (nats) | of it evidence | of it price | stops after (ref s) | noise model | roots answer / truth | r2 clean | the answer has |
|---|---|---|---|---|---|---|---|---|---|
| II_6_15b | found |  |  |  | 82 | normal | 1 / 1 | 1.00000 | the law |
| I_12_11 | found |  |  |  | 58 | normal | 2 / 2 | 1.00000 | the law |
| I_44_4 | found |  |  |  | 38 | normal | 1 / 1 | 1.00000 | the law |
| shearflow2 | found |  |  |  | 41 | normal | 2 / 2 | 1.00000 | the law |
| test_18 | found* | +0.2 | -2.6 | +2.9 | 111 | lognormal | 1 / 2 | 0.99999 | found, equivalent form (one root (c^2 k_f + r^2 H_G^2) / (r^2 G); the two-root form scores .2 higher) |
| predprey2 | nearly | +2.8 | +2.9 | -0.1 | 104 | normal | 3 / 2 | 1.00000 | nearly: equivalent form y - y/(c + x) - .075 y^2 with a free c = 1.002 (the truth with c fixed at 1 scores 2.8 higher) |
| I_50_26 | search | +1242.3 | +1151.5 | +90.7 | 110 | normal | 7 / 2 | 0.97455 | `exp: cos(mul(x2, x3)) + ln(add(mul(x2, x3), x4)) + ln(x1) + mul(add(c*` |
| shearflow1 | search | +645.7 | +657.9 | -12.2 | 39 | normal | 1 / 1 | 0.62291 | `cube(cos(c*x2))` |
| I_30_3 | search | +100.1 | +49.7 | +50.3 | 111 | normal | 1 / 1 | 0.99989 | `mul(exp(c*add(add(cos(add(mul(x2, x3), c*sin(add(mul(x2, x3), c*sin(ad` |
| predprey1 | search | +46.5 | +14.9 | +31.6 | 111 | normal | 2 / 3 | 0.99914 | `mul(sq((c + add(add(c*sq(div(x1, x2)), sqrt(div(x1, x2))), c*exp(c*x1)` |
| barmag1 | prior | -5.9 | +15.2 | -21.1 | 111 | lognormal | 5 / 2 | 0.99596 | `cos(x2) + mul(cos(x1), x1) + sin(x2) + sq(add(sin(x2), x1)) + x1` |
| bacres2 | prior | -7.5 | +1.4 | -8.9 | 59 | normal | 1 / 1 | 0.99996 | `div(x2, (c + x1))` |
| I_39_22 | prior | -23.2 | -49.1 | +25.9 | 111 | lognormal | 3 / 1 | 0.99999 | `exp(sq(div(x3, x4))) + inv(ln(x4)) + mul(div(mul(x1, x4), x3), x2)` |
| III_14_14 | prior | -35.5 | +3.3 | -38.8 | 111 | normal | 3 / 2 | 1.00000 | `inv(exp(x5)) + mul(exp(exp(sub(ln(div(x3, x5)), ln(div(x4, x2))))), x1` |

Totals over the 26: found now 12, an equivalent form 1 (found*), nearly 1, search miss 7, prior miss 6.
- Search misses (truth higher by 46 to 1313 nats): I.50.26 twice, shearflow1 twice, I.30.3, test_1, predprey1 at 1 %. Six of the seven are laws that are ONE product or ratio with a sin or cos factor: x1 cos(w t) (1 + a cos(w t)), cos x cos y / sin y, sin^2(n t / 2) / sin^2(t / 2), 1 / sin^4(t / 2). The answers are sums of 7-8 unrelated roots or one deep nest; five of the seven runs use the whole budget, shearflow1 stops on its own after 39-46 s. test_1 has a second cause: from the model's fixed starts the true structure scores -1938, from the true constant (sin(.5 t)) 536, so the search could not have recognised it even if proposed.
- Prior misses (the answer scores higher by 6 to 35 nats): in 5 of 6 the truth has the better evidence (+.6 to +15) and loses on price (-9 to -46): bacres1 and bacres2 (y / (c + x) is 8.9 nats cheaper than x y / (c + x^2)), test_18 clean, barmag1, III.14.14 at 1 %. In I.39.22 the lognormal model is chosen and an answer with two extra roots has 49 nats more evidence than T kb n / V.
- Observation for the model's owner, not a conclusion: equivalent forms differ in price by 9 to 46 nats (III.14.14 clean: the found form is 8.9 nats cheaper than the plain product form; test_18 clean: an answer with a seven-term second root is 45.9 nats cheaper than the two short true roots).

Check of that observation (coordinator: c65240f stores a state with prior 0 in adopt() after the deadline): the answer's stored price, recovered as the truth's lprior minus the stored difference, is exactly 0 in 4 of the 26 runs, all at the full budget: test_18 clean, bacres2 clean (counted found), III.14.14 at 1 %, barmag1 at 1 %. So three of the six "prior" verdicts are this bug, not the prior; I.39.22 is not (stored price -50.6). The 15 runs that reached the budget (100 reference s or more) are to be rerun once the fix is pushed; the search misses do not depend on it (their answers carry a price).

Rerun of all 26 with the fix (c65240f + the one line of 1f2ca96: the placeholder returned past the deadline carries its prior; `results/speed/srb_operon_only_merged_c65240f_pricefix.jsonl`). 20 of 26 answers are unchanged. Corrected split:
| | found | equivalent form | nearly | search | prior |
|---|---|---|---|---|---|
| clean (12) | 6 | 0 | 0 | 4 | 2 |
| 1 % noise (14) | 4 | 2 | 1 | 5 | 2 |
Changed: test_18 clean prior -> search (+83.3: evidence +41.4, price +41.9; right first root, wrong second, r2 .99974); bacres2 clean found -> prior (-0.8: `cube(inv(x1)) + div(x2, x1)`, r2 .99999; its first-pass win was by the missing price); III.14.14 at 1 % prior -> equivalent form (the law as x1 exp((x3 / x5) / (x4 / x2)) + x1, same evidence, r2 1.00000); barmag1 at 1 % prior -> search (+30.1: evidence +16.9, price +13.2); I.39.22 at 1 % stays prior but closer (-3.4: evidence -22.5, price +19.1; lognormal chosen, answer `mul(mul(add(div(x1, x3), c*exp(div(x3, x4))), x2), x4)`).
Search misses now 9: the six with a sin / cos factor in one product or ratio (unchanged: I.50.26 x 2, shearflow1 x 2, I.30.3, test_1), barmag1 (sin x and sin(x - y)), test_18 clean, predprey1 at 1 %. Prior misses now 4: bacres1, bacres2 x 2 (the truth x y / (c + x^2) is 8.9 nats dearer than y / (c + x) and fits only .6 to 1.4 nats better on this range), I.39.22. The price observation above was the bug: no answer carries a price of 0 any more.
(The paragraph below was written on the first pass; with the fix the counts are 6 of 13 for the main cause, unchanged, and 3 of 13 for price.)

One cause for most: of the 13 still missed, 6 are the search not reaching a single product / ratio that contains a trigonometric factor (gaps of 100-1300 nats, so it is not a close call and not the prior); the second cause, 5 of 13, is the price of the true form against a cheaper near-equivalent.

## 7. Future work (measured, not done)
- p >= 50: MINPACK's own QR over all 1 + K + n parameters on the greedy path is 56 of 94 s of LM time (rand DEV seed 23). Variable projection would cut it to the n constants,
  but as implemented here it changes 1-16 % of scores by > 0.01 nats and loses 34-63 of ~550 fits; it needs a proper treatment of rank-deficient designs first.
- Poisson / NB data: every fit is LM with ~130 Jacobians; 9 of the 12 DEV timeouts.
- The pool build is still 15-25 s per noise model at p = 4, N = 750 (library 10 s once, screen 9 s, refit of singles 7 s) and is not interruptible by the budget.
- Mixing: 4 of 25 SRBench MAPs differ between two codes with identical scores; the stop rule rarely fires on noise-free data (40 sweeps used).

## 10. Speed on the frozen version (base a331ec8, branch search-additive)

Rule: one change = one commit; same equation and lp within 1e-6 on the 45 sets of `tools_speed/identity_sets.tsv` + the 20 frozen draws (`identity_sets_65.tsv`), at a fixed amount of search.
Check (`tools_speed/identity.py`, `identity_run.sh`, `identity_cmp.py`): the search's clock is a count of exact fits, the deadline a number of fits per noise model (`identity_steps.txt`, from a 60 s pilot; 58 of 65 sets were stopped by the clock, 7 run unlimited); wall time is measured outside. 104 runs (set x noise model). The base run twice: identical equations, lp and fit counts, times within 2-3 %.
The identity sets hold no N = 10,000 case; two are to be added for timing before step 2.

Profile of the base at fixed steps (cProfile, 4 sets): `Peel.solve` 59-86 % (classic Coulomb 77, products 86, p = 1000 73, frozen p = 500 59), of it the Gram columns and passes over the candidate matrix; the exact fits (`Model.fit`) 1-12 %.

### Step 1: `Peel.solve` (4be1f69) - accepted
Same numbers, less work: `add()` kept per ordered set (the swap loop asks again for the set it came from); the pseudo-inverse's own operations without its wrapper (bit-identical to `np.linalg.pinv` on 21,000 matrices; 1 x 1 inside 1e-100..1e100: the reciprocal); row sums over few columns column by column; no concatenation; the two projection passes skipped when nothing is projected out.
Identity: 104 of 104 runs the same equation, lp difference exactly 0, same number of fits.

| group | runs | median s before -> after | p90 before -> after | sum before -> after | median ratio |
|---|---|---|---|---|---|
| p > 200 | 10 | 76.8 -> 56.6 | 118.7 -> 84.2 | 828 -> 573 | 0.69 |
| N = 10,000 | 0 | - | - | - | - |
| products (autofe, odd) | 13 | 93.6 -> 66.9 | 242.8 -> 163.2 | 1609 -> 1169 | 0.74 |
| rest | 81 | 52.2 -> 41.8 | 126.8 -> 86.9 | 5152 -> 3928 | 0.74 |
| all | 104 | 59.2 -> 47.6 | 129.7 -> 100.6 | 7589 -> 5670 | 0.73 |

Loser: an LU inverse of the small Gram matrix in place of the pseudo-inverse (e7197a5): faster by about one more point, but 3 of 104 runs gave another equation and 10 another number of fits (round-off moves near ties). Rows in `results/speed/identity/rejected/`. A plain inverse also fails outright on singular sets.
Not done: a literal updated Cholesky / QR. After this step what is left in `solve` is one pass over the candidate matrix per chosen term (the Gram column) and the set-up passes; a factor update removes neither and changes round-off. Repeated calls with the same (factor, weights, projected space) are only 8-20 % of the calls, so keeping the matrix between calls does not pay.

### Timing protocol, corrected
Times of separate batches are not comparable to better than about 10 % per run (what else runs on the 4 cores, above all the N = 10,000 sets, moves them). From here on times are paired: the versions run side by side on the same set at the same moment (`tools_speed/identity_paired.sh`, `paired_cmp.py`), 25 sets = 39 runs over the four groups. The identity check itself stays on all 67 sets.
Paired, base -> step 1 (w_s1 = 4be1f69): all 0.77 (median of the per-run ratios); p > 200 0.75, N = 10,000 0.82, products 0.70, rest 0.82. Median seconds 67.2 -> 52.0, p90 168.5 -> 119.2. (The batch figure 0.73 above is the unpaired one.)

### Step 2 (301b41b) and step 3 (79f2ed1) - dropped, reverted
Step 2: `Peel.solve` keeps its candidate matrix and a scratch between calls and leaves out passes that multiply by 1. Step 3: an exact fit evaluates the parts of a tree without free constants once.
Both are bit-identical on all 107 runs (67 sets). Paired time against step 1: step 2 0.99 (p > 200 0.96, N = 10,000 0.99, products 0.98, rest 1.00); step 3 on top 1.03 (1.01, 1.02, 0.97, 1.06). Under the 10 % rule both go; a spot check of four sets in a separate batch had suggested 15-20 %, which was batch noise.
Rows: `results/speed/identity/rejected/`, `results/speed/identity/paired/steps123_*.jsonl`.
At N = 10,000 the exact fits are 34-37 % of the time after step 1 (cProfile), of it the difference Jacobian 18-24 %; the memo of constant-free parts does not reach it, analytic derivatives would change round-off.

### Step 4: the finiteness proof (b847b53) - accepted
`model.finite` tests all cells of one depth at once (`boxes`: the interval rules of `box` on arrays) in place of one cell at a time. The verdict rule is unchanged and does not depend on the order of the cells: false at a failing cell at depth 12 per input, or at failing cell number f + 1 with 2 f + 3 > cap.
Verdicts, old against new, on every tree of every scored state of the 67 sets (300 fits each; `tools_speed/finite_old_new.py`, rows `results/speed/identity/finite_old_new_verdicts.jsonl`): 37,244 trees, 0 verdicts differ at cap 2000 (33 not proven) and 0 at cap 100 (35 not proven).
Time of those proofs: cap 2000: 9.5 s -> 2.4 s in total, of it N28 Breit-Wigner 9.0 -> 0.26 s; everywhere else the proof was already a few hundredths of a second and stays there (cap 100: .9 -> 2.2 s over all 67 sets: the array version costs about .03 s more per set where nothing needs splitting).
Identity: 107 of 107 runs the same equation, lp difference 0, same number of fits. No measurable change of the run time outside N28 (under the 10 % rule this is the last step).
Not changed: the cut to 100 cells per tree after the deadline (infer.py `Model.finite`). With the proof this cheap the cut may no longer be needed; lifting it changes answers (N28 seed 2), so it is the owner's call.

### Total against a331ec8 (head = step 1 + step 4)
Same equation and lp (difference exactly 0) and the same number of fits on all 107 runs of the 67 sets, at fixed steps.
Time, paired (39 runs, step 1; step 4 adds nothing measurable outside N28): all 0.77 of the base (median of per-run ratios; median 67.2 -> 52.0 s, p90 168.5 -> 119.2 s); p > 200 0.75, N = 10,000 0.82, products 0.70, rest 0.82.
Where the rest of the time is (after step 1): `Peel.solve` 48-54 % at N = 10,000 (measured after step 1; on the other sets it was 59-86 % before the step and was not measured again): one pass over the candidate matrix (candidates x up to 1000 rows) per chosen term for its Gram column, and 5 set-up passes per call; at N = 10,000 the exact fits 34-37 %, of it the difference Jacobian 18-24 %. Neither can be cut further without changing round-off (tried: LU inverse - fails identity) or without gain (tried: buffers, skipped passes, memo of constant-free parts - identical, 0-4 %).

### If answers only had to be equally good, not identical (for the owner; nothing here is implemented)
Bounds are rough: shares from cProfile of the base at fixed steps (4 sets at N <= 1000: `Peel.solve` 59-86 % of the run, of it set-up passes about 2/5 and the add / swap loop about 3/5; exact fits 1-12 %) and of the head at N = 10,000 (solve 48-54 %, exact fits 34-37 %, of them the difference Jacobian 18-24 % and tree evaluation 15-20 %). "Saves" = share of the run time of the head; none of it is measured. Each item needs a quality test (recovery and score on fresh draws), not the identity check.

| change | what it removes | rough bound | risk to the answers |
|---|---|---|---|
| float32 screen in `Peel.solve` (candidate matrix, its norms, Gram columns; the chosen set refitted in float64 as now) | the passes over the candidate matrix are bound by memory traffic; half the bytes | 20-30 % at N <= 1000, 15-20 % at N = 10,000 | near ties among candidates move (as with the LU inverse: 3 of 104 runs); the exact score still decides, so quality should hold |
| compiled kernel for `solve` (one fused pass for scaling, norms, projection and the product with the residual; Gram columns in blocks) | 5 set-up passes -> 1-2, Python overhead of about 30 `add` calls per solve | 20-35 %; with float32 together about 40 % | none in principle, but summation order changes, so not bit-identical |
| fewer swaps in `solve` (one swap round per added term, or swaps only at the final size) | about 3/4 of the `add` calls | 20-30 % | real: the swap loop is what repairs greedy mistakes; expect some lost laws among products of several factors |
| factor update in `solve` (Cholesky of the chosen set, updated on add / remove) | the pseudo-inverse and the small products around it | 5-10 % (9-10 % at N = 10,000) | low; breaks on singular sets unless the pseudo-inverse is kept for those |
| analytic derivatives in `Model.fit` | one tree evaluation per free constant and Jacobian call | 12-16 % at N = 10,000, under 5 % elsewhere | low: the optimum is the same to the tolerance; lp moves at about 1e-8, near ties can flip |
| fewer restarts (NST = 4 starts to a loose tolerance first, finish one per distinct optimum; `entry`'s 2 relinearisations -> 1 where the first changes nothing) | repeated fits into the same basin; repeated solves | 10-14 % at N = 10,000 from the starts; up to 15-20 % from the relinearisations | starts: low; relinearisations: moderate for non-normal noise and nested contexts |
| rows of the screen (now up to 1000) -> 500 for N >= 1000 | half of every pass | 25-35 % where N >= 1000 | moderate: weaker screens at low signal; the exact score still uses all rows |

Reading: the large gains are all in the passes over the candidate matrix (float32, compiled kernel, fewer rows, fewer swaps); together they could bring the run to roughly half of the head's time. The two items of the original list that touch the fits (analytic derivatives, loose-first starts) matter only at large N. The cut of the finiteness proof to 100 cells after the deadline is a separate candidate for after the final checks: the proof is now cheap enough to run it in full (it changes answers, e.g. N28 seed 2).
