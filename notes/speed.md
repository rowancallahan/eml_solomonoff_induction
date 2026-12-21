# Speed (branch `speed`, cut from graph-v2 19b5e75, code fbadc8b)

Goal: fit faster and reach depth sooner at equal or better parsimony, recovery and calibration. Headline budget: graph_eml.py + bench_unified.py <= 500 lines.
Sub-branches: git cannot hold `speed/<idea>` next to `speed`, and only `speed` may be pushed, so each idea is a local branch `speed-<idea>` whose diff is
`notes/speed_patches/<idea>.patch` (against `speed-budget`; `budget.patch` against fbadc8b). Harness: `speed_bench.py`. Rows: `results/speed/`.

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
| combo = fitfast + libmemo + rows | 0 | 52.5 | 9 | 7 | |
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
