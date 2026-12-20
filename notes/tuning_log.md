# SVI tuning log (2026-12-20). Recovery = top-ranked snapped tree exact up to a+b f (bench.recovered)
CPU shared with the baselines agent the whole time, so timings are noisy (and include the first-fit compile).
"hard set" = exp(exp x)@D2 + {1/x, exp(exp x), exp(-x), ln x, x}@D3, 3 seeds = 18 fits.

| # | change (one at a time) | result |
|---|---|---|
| 0 | original: 16 restarts x 6000 steps, keep best-final-ELBO restart, top snap | D2 8/18, D3 6/24 |
| 1 | pool snaps of ALL restarts, refit a,b by LS, rank by profiled Gaussian evidence + 2^-bits prior (same fits) | D2 16/18, D3 17/24 (13 s, 27-38 s/fit) |
| 2 | 64 restarts x 3000 steps | hard set 9/18 -> 14/18, true tree in top-5 18/18 |
| 2b | 64 x 2000 (same), lr 0.05 (10/14, worse), init_to_sample (8/18, worse) | keep lr 0.02, init_to_uniform |
| 3 | D4 (x,1/x,ln x,exp(-x),ln(e-ln x),exp(-exp x)) 32x1500: final params only vs pool 10 checkpoints along each run | 12/17 -> 16/18 (~27 s) |
| 3b | 30 checkpoints / t_hi=2.0 | 16/17, 16/18: saturated |
| 4 | cache the jitted vmap(SVI) across fits + vectorized scoring of all trees | D4 fit 27 s -> ~8 s; 32x1000 c10: 17/18 |
| 5 | low-budget D4 ablation (16x1000): base 13/18; init_scale 0.1: 11; 1.0: 17; **2.0: 18**; no annealing: 13; search 0.2: 13; lr .05: 13; lr .01: 15; c50: 15 | init_scale is the knob; annealing irrelevant |
| 5b | 8x500: init_scale 0.5/1/2/4 -> 13/17/18/18 (3 s/fit) | |
| 6 | **control: same pipeline, 10 SVI steps (= sampling the broad init guide and scoring)**, 8 restarts | D4 18/18 |

Finding from 6: the original targets are small trees (<= 4 eml nodes, ~10-14 live gate bits), so
"sample ~10^4-10^5 discrete trees and score each exactly" already finds them. To test SVI itself I
added random locally-identifiable trees T4a/b/c (7/8/9 nodes at D=4; T5a/b at D=5, not run) to bench.py.

| # | hard random trees T4a-c, 3 seeds (9 fits), 64 restarts x 1000 | recovered |
|---|---|---|
| 7 | SVI init_scale 2 / 0.5 | 1/9, 1/9 |
| 7c | random control (10 steps), 64 restarts / 512 restarts (1M trees, 44 s) | 5/9 / 8/9 |
| 8 | constant temperature 0.03 / 0.1 / 0.3 / 3 | 3, 1, 2, 1 |
| 9 | greedy polish: add all 1-flip neighbours of top-20 trees, 5 rounds | 1/9 (rand+polish 5/9): near-misses are not 1 flip away |
| 10 | tempered likelihood beta 1e-2 -> 1 / 1e-3 -> 1 | 1/9, 1/9 |
| 11 | diagnosis: final ELBO losses ~1e260: overflowing soft trees (exp(exp)) dominate the Gaussian ELBO | |
| 11b | Student-t likelihood nu=1 / nu=4 (losses now O(10^3), guide scales shrink) | 2/9, 3/9 |
| 11c | + clamp every node to +-1e8, lr .05 | 0/9 (reverted) |
| 12 | 512 restarts x 200 steps / lr 0.005 | 4/9, 4/9 (less SVI movement = closer to random) |

## Final config (eml_svi.fit defaults)
32 restarts x 1000 steps, 10 checkpoints, Adam lr 0.02, AutoNormal(init_scale=2.0), temp 1 -> 0.02
over the 2nd half, Student-t(nu=4) likelihood, stick-breaking alpha=1; posterior = pooled snaps
(200 draws per saved guide) scored by profiled Gaussian evidence + 2^-bits prior.

| D | original targets | hard trees T4a-c | random control, same pipeline (10 steps) | median s/fit |
|---|---|---|---|---|
| 2 | 16/18 | - | 16/18 | 1.9 |
| 3 | 22/24 | - | 22/24 | 4.8 |
| 4 | 29/30 | 1/9 | 29/30 + 2/9 | 8.2 (max 25, first fit compiles) |
Every non-recovered original case is exp(exp x) (D2, D3), where the true tree is in the top 5 but
exp(exp x) - ln x or - x wins: after standardizing y the extra term is ~0.005, below the 0.05 noise,
and both trees have the same bit count. That's an identifiability limit of the benchmark, not search.

## Honest conclusions
- Biggest wins: (1) pooling + exact rescoring instead of best-ELBO selection; (2) pooling along
  the trajectory (checkpoints); (3) broad guide init (init_scale 2), then compile caching for speed.
- On this benchmark, SVI is not what does the work. Sampling the broad initial guide and scoring
  exactly matches it on all original targets and beats it on 7-9-node trees. The soft relaxed tree
  pulls the guide into basins (soft fit good, snapped fit bad) that are many bit flips from the
  truth. That's the relaxation gap Gupta & LaGrow (2604.23256) also report.
- Open (untested): REINFORCE/control-variate gradients on hard Bernoulli gates; per-slot
  {1, x, child} categorical gates; making the guide match tree structure (correlated gates).
