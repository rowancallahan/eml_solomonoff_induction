# infer-rb: Rao-Blackwellisation, NumPyro baselines, depth (branch infer-rb from graph-v2 19b5e75; graph_eml.py unchanged)

**Verdict.**
1. **RB works where the chain mixes, but not in the headline.** On the exact tiny set, RB masses roughly halve the error of visit counts at +0.3% time
   (50 sweeps with RB ≈ 100–200 without). On classic, the headline fast path stops the chains (40 sweeps, early stop) long before they mix. Error there is bias,
   not Monte Carlo noise, so RB barely helps (seed sd 0.109 → 0.106, Brier 0.218 → 0.212). The current `mass` is not a visit count: it is lp normalised over every
   scored state (cache), and it stays the best-calibrated estimator (Brier 0.121). **Recommendation: keep the cache mass in the headline.**
   Use `rb.py` for inclusion probabilities, and for masses only when chains are run long enough to mix.
2. **The RB mixture predictive loses to the MAP plug-in on classic** (better in 21% of runs; median rel. test RMSE 2.3e-3 vs 1.5e-3). Alternatives that fit within the noise
   add extrapolation error on the test grid. The mixture is the Bayes answer, but it does not win this metric.
3. **NumPyro NUTS on the constants of a fixed structure agrees with LM + Laplace** (sd ratio 1.00, range 0.94–1.09; identical 90% coverage). Laplace is ~100–300× faster
   (0.01 s vs 3 s). Laplace stays. Under-coverage on Gompertz / logistic (0.70) is shared by NUTS, so it belongs to the posterior / noise model, not the approximation.
4. **NumPyro DiscreteHMCGibbs on root inclusion** (leaf pool, p = 50, N = 60, correlated inputs, closed-form evidence equal to graph_eml's to 1e-12) reaches the
   same MAP within 1–77 Gibbs iterations, as does the custom chain from its screen start. Neither wins time-to-MAP on this problem. NumPyro costs ~30 s per 20k iterations;
   the custom chain takes 6–8 s total. NumPyro is a usable, proof-free reference sampler for linear-in-b pools.
5. **Speed: the time is not in the moves.** Profile of one classic fit (Gompertz, 14 s): pool building with exact LM fits 8.5 s, chains 5 s, deep move < 0.1 s.
   A data-driven deep proposal (goal 2a) would not buy speed, so it was not built. The lever is fewer exact rescorings in `Model.build`.
6. **Depth: median time-to-MAP goes 0 → 10 → 42 → 98 s from MAP depth 0 to 4 (rand), and recovery collapses at depth ≥ 4** (DEV draws, table below). At depth 3–4 the MAP is
   found at 60–95% of the run, so these fits are search-limited. Timeouts (300 s cap) are 15/50 rand and 3/20 classic, mostly p ≥ 50 or N = 1000.

No VAL run: no candidate changes the headline (RB is post-processing, and it does not change the MAP, recovery or speed of fbadc8b).

## 1. RB (`rb.py`, 42 lines)
Kernel K: a uniform mixture over a fixed coordinate set R (roots seen, plus the exp top) of exact Gibbs flips "c in / out given the rest". Each flip is π-invariant, so
π(A) = E_π[K(S, A)] and π(c ∈ S) = E_π[π(S+c) / (π(S+c) + π(S−c))]. Every term is an exact cached score.

Tiny set (`rb_check.py`, sampler-check's truncated exact posterior, headline moves, 10 seeds × 4 chains; RMSE over seeds):

| data | sweeps | top state: exact / RMSE visit / RMSE RB | TV visit / RB | top-node inclusion RMSE visit / RB | s chain / s RB |
|---|---|---|---|---|---|
| linear | 200 | .811 / .036 / .034 | .047 / .044 | .031 / .0008 | 16.5 / 0.04 |
| exp | 200 | .831 / .066 / .025 | .083 / .040 | .024 / .023 | 18.1 / 0.07 |
| powerlaw | 200 | .921 / .015 / .011 | .036 / .027 | .013 / .006 | 18.1 / 0.05 |
| counts | 200 | .899 / .028 / .026 | .047 / .041 | .023 / .011 | 20.6 / 0.08 |
| linear | 50 | .811 / .084 / .071 | .100 / .083 | .083 / .003 | 9.9 / 0.01 |
| exp | 50 | .831 / .358 / .156 | .361 / .162 | .147 / .146 | 10.7 / 0.02 |
| powerlaw | 50 | .921 / .080 / .028 | .104 / .047 | .018 / .010 | 10.6 / 0.01 |
| counts | 50 | .899 / .076 / .045 | .106 / .068 | .037 / .017 | 13.1 / 0.01 |

Classic structure mass (`calib_rb.py`, 40 targets × {1%, 5%} × 3 seeds = 240, headline `fit1`; MAP-family mass vs recovered):

| estimator | mean mass | Brier | ECE | seed-to-seed sd | reliability bins (mean → recovered (n)) |
|---|---|---|---|---|---|
| cache (current) | 0.813 | **0.121** | **0.138** | **0.025** | .30→.57 (7), .51→.85 (34), .70→.90 (51), .89→.72 (46), .98→.99 (101) |
| cache after RB scoring | 0.812 | 0.121 | 0.138 | 0.025 | same |
| visit | 0.584 | 0.218 | 0.299 | 0.109 | .08→.74 (34), .30→.67 (21), .48→.84 (64), .70→.98 (52), .87→.97 (34), .98→1.0 (35) |
| RB | 0.592 | 0.212 | 0.291 | 0.106 | .08→.74 (34), .30→.67 (21), .48→.83 (59), .71→.98 (56), .88→.97 (39), .99→1.0 (31) |

Recovered 0.883, median 32 s per fit, RB +0.7 s median (max 88 s: neighbour fits). The cache is over-confident in its .89 bin, mostly on Planck, Bateman,
relativistic and Haldane failures, where it reports 0.85–0.97. Visit / RB give 0.0–0.6 there: lower on failures, but also far too low on successes.
58 of the 240 mixture rows are nan (a state infinite on the test grid, before the fix in `rb.predictive`). Their medians use the finite runs.

## 2. NumPyro (`numpyro_cmp.py`)
Constants, true structure fixed (6 classic targets × 2 noise × 5 seeds; NUTS 1000 + 2000, wide priors, started at the Laplace point; LM started in the true basin):

| target | Laplace cov90 | NUTS cov90 | NUTS sd / Laplace se | s Laplace / NUTS |
|---|---|---|---|---|
| Arrhenius | 1.00 | 1.00 | 1.00 | 0.01 / 2.9 |
| Michaelis-Menten | 1.00 | 1.00 | 1.00 | 0.00 / 2.6 |
| Gompertz | 0.70 | 0.70 | 1.00 | 0.02 / 3.5 |
| logistic | 0.70 | 0.65 | 1.00 | 0.01 / 2.8 |
| damped | 0.90 | 0.90 | 1.01 | 0.01 / 3.1 |
| Bateman (4 runs) | 0.75 | 0.75 | 1.00 | 0.08 / 3.3 |

Inclusion (`results/np_incl.jsonl`, 10 seeds): both find the same MAP. Custom: at its screen start, 0.2–0.5 s (build). NumPyro: Gibbs iteration 1–77, MAP frequency 0.31–0.86.

## 3. Depth (`depth_rb.py`; rand-bench DEV draws: rand seeds 0–49, classic laws 50000–50019; generating-family fit; depth = MAP's deepest root, +1 for an exp top)

| MAP depth | rand n | strict | median time-to-MAP s | median total s | classic n | strict | time-to-MAP s | total s |
|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 7 | 0.0 | 16.9 | 1 | 0 | 0.0 | 44.7 |
| 1 | 4 | 0 | 14.2 | 43.6 | 5 | 2 | 14.2 | 15.5 |
| 2 | 8 | 5 | 9.5 | 29.1 | 5 | 2 | 13.2 | 24.1 |
| 3 | 5 | 3 | 42.3 | 95.5 | 2 | 0 | 15.2 | 22.4 |
| 4 | 2 | 0 | 97.5 | 102.2 | 2 | 0 | 24.6 | 137.7 |
| 5+ | 0 | - | - | - | 2 | 0 | 65.7 | 82.9 |

By family (rand, strict/n): sparse_lin 7/9, law 3/3, mult_log 2/5, periodic 2/4, rational 1/7, lin_odd 0/7.
Caveat: the depth here is the MAP's, so for misses it is the depth of a wrong answer. The truth's depth is not computed for jittered strings.
