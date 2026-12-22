# Noise: exact recovery and calibration under realistic noise

Branch `noise` (cut from graph-v2 05194ce, code fbadc8b). Sub-branches are `noise-<idea>` (git cannot hold `noise/<idea>` beside a branch `noise`).
Harness: `noise_bench.py` (`jobs`, `srb`, `af`, `gap`, `rob`, `table`, `pack`). Rows: `results/noise_*.jsonl`. Frozen holdout untouched; VAL run once (below).

## Diagnosis (fbadc8b)
- SRBench 0.01 (srbench rows): 19/54 solved at noise 0, 7 at 0.01. Of the 14 lost: 10 have the exact structure but unsnapped coefficients / a spurious intercept
  (the strict check rounds to 3 decimals: `4.8e-5 + 0.0794 q/(eps r)` fails), 3 a wrong structure (barmag1, predprey1/2), 1 budget.
- Cause 1, likelihood/prior: with g = N the evidence is flat in the fit once rss/zz < 1/N. Truth and approximant tie on fit, and a free coefficient costs only
  1/2 log(1+N) = 3.3 nats, less than the bits of a rational, so coefficients are never snapped.
- Cause 2, representation: (a, b) could not be snapped at all (only constants inside trees).
- autofe SNR 2 (18 cells, 14 misses, `results/noise_gap_base.jsonl`): the truth scores below the MAP in 10, search miss in 2, ties otherwise. A weak true leaf adds
  -0.7 to 6 nats of evidence (net of its g charge of 2.65-3.45) against 3.1 nats of bits; single-exp loses to `exp: x1` by 3-7 nats. The g charge alone does not
  drop the weak terms: at SNR 2 and N = 200 they are not identifiable. No variant below changes these cells.

## Variants (all logged, losers included)
| branch | change | surrogate result | verdict |
|---|---|---|---|
| noise-snap | coefficients (a, b) can be rationals (State.fix; denominators 1-4 within 5%, intercept also 0); cost LN2 (CR - CF + rat_bits); g = N | smoke only: intercept -> 0 is the only snap taken (lv1, barmag2 still unsolved) | loser: at g = N a snap never pays |
| noise-ebg | local empirical-Bayes g, g = clip(((N-1-d) - (N-1)q) / (q d), 0, 1e12), q = rss/zz, in `lev` and the fast score | smoke: solves barmag1 at 0.01, keeps I_12_5 at 0 | kept as a part |
| noise-ebsnap | both; a snapped state is scored at the g of its free form; greedy snaps | srb 11/14 (base 1), autofe SNR 2 3/18 (base 4), rand 12/30 (base 13): the two losses are wrong snaps at SNR 2 | loser |
| noise-ebsnap3 | each coefficient snap must gain 3 nats | srb 7/14, others = base | loser (too strict per step) |
| noise-ebsnapL | greedy snaps, then free the weakest snap while its leave-one-out gain < ln 10; Jacobian re-evaluates one root per constant | srb 10/14, autofe 4/18, sanity 16/16, rand 13/30, rand_classic 2/10: no loss on the surrogate | loser on the full SRBench set: see below |
| noise-ebsnapP | as ebsnapL, but the search runs at g = N; every scored state is rescored at the EB g at the end (no refit), then snaps | srb 11/14, 0 budget errors; other sets = base | **winner** |
| noise-student | OPTIONAL `noise="student"` (t, 4 df; `ROBUST=1` adds it to the domain rule) | see Optional modules | optional, not in the headline |
| (not a branch) | LM `x_scale="jac"` | no speedup | dropped |

Why ebsnapL lost: on clean data the uncapped EB g rewards every further decimal of fit with hundreds of nats, so when the truth is out of reach the search
chases ever larger approximants (strogatz_bacres1 at noise 0: 14 s -> 112 s, K 2 -> 6) and the 120 s budget is hit on 59 of 108 SRBench runs.
ebsnapP keeps the g = N search (which stops once fits tie) and uses the EB g only to rank what was scored and to decide snaps.

Leave-one-out gains at 1% noise: correct snaps 2.2-5.1 nats; a wrong snap at SNR 2 0.21; vdp1's true 10 0.27; lv1's 3 2.19 (just under ln 10: lv1 stays unsolved).

Not tried: empirical-Bayes noise estimate from replicates / residual smoothing; LM early abort (20% of LM calls hit max_nfev and take ~70% of the time);
variance root in this branch (calibration branch has it; HC3 columns here show what a robust interval gives).
