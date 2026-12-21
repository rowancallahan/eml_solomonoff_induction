# Score gap on the v2 misses (branch graph-ablation)

`score_gap_v2.py` (v2 code from origin/graph-v2 at 11f35fc, unedited) -> `results/score_gap_v2.jsonl`, one row per miss (45 = every `recovered: false` row of results/v2_classic.jsonl for the nine equations; the generating-noise (normal) run).
For each run the true graph is built by hand and scored with v2's own `Model.state` (exact log evidence `lev` + log prior `lpr` = `lp`; free constants from v2's grid start and from the true values, then `polish`; best kept).
d = truth - MAP, so **d > 0 is a search miss** (the target prefers the truth), **d < 0 is a prior/likelihood miss** (the target prefers the MAP). Split: prior miss if lev(truth) >= lev(MAP), likelihood miss if lev(truth) < lev(MAP). "tie" = same graph (|d| < .05).

**Two MAPs.** The recorded rows do not reproduce under 11f35fc: re-running the same seed with the same code gives a different MAP in 19 of 45 runs (26 reproduce exactly; the file looks like it predates the last code edits). So the gap is given against both the recorded MAP (lp, bits, K from the row; lev/lpr recomputed from them) and the MAP of a fresh run (which also gives the move-reachability and "visited" columns).

## Expressibility
All nine truths are expressible in v2's node set. Forms that carry one constant too many are rank deficient and score -inf (`b` rescales them): e.g. `b inv(c + a exp(d t))`, `b x0 (c + a q)^-1/2`, Haldane as `b x/(c + a x^2 + d x)`. The scored forms fix the redundant constant (1 as a rational, or the leading coefficient 1 of the denominator):
Hill n=2 `inv(c + x^2)`; Hill n=3 `inv(c + x^3)`; Monod `inv(c + x)` (each also scored as `x^k/(c + x^k)`); Haldane `x/(x + c + a x^2)` and `inv(c + inv x + a x)`; logistic `inv(c + exp(a t))` (cheapest; the first version `inv(1 + exp(d + a t))` was a dominated 4.8-nat-dearer parametrisation and overstated the gap);
relativistic `x1 inv(sqrt(1 + a (v/c)^2))` (also all-rational `1 - (v/c)^2`); Planck `x^3/eml(x/T, eml(1,1))` (pure EML, `exp - 1` = eml(., e)) and `x^3/(c + exp(x/T))`; competitive `x/(x + c + a I)`; Bateman two roots `exp(a t), exp(b t)` and one root `exp - exp`.

## Table
| equation | misses | truth bits | MAP bits (recorded) | median d_lp (lev / lpr) vs recorded | search / prior / lik / tie (recorded) | median d_lp vs rerun | search / prior / lik / tie (rerun) |
|---|---|---|---|---|---|---|---|
| Hill n=2 | 5 | 19.3 | 19.3 | +3.1 (+3.8 / -0.7) | 5 / 0 / 0 / 0 | +0.0 | 0 / 0 / 0 / 5 |
| Hill n=3 | 6 | 17.8 | 17.8 | +1.0 (+3.1 / -1.4) | 4 / 1 / 0 / 1 | +0.0 | 0 / 1 / 0 / 5 |
| Monod | 2 | 11.8 | 11.8 | +2.8 (+2.4 / +0.3) | 2 / 0 / 0 / 0 | +0.0 | 0 / 0 / 0 / 2 |
| Haldane | 6 | 27.6 | 16.5 | -6.0 (+0.3 / -6.3) | 0 / 3 / 3 / 0 | -6.0 | 0 / 3 / 3 / 0 |
| logistic | 2 | 19.7 | 17.0 | -1.1 (+0.0 / -1.2) | 0 / 1 / 1 / 0 | -1.1 | 0 / 1 / 1 / 0 |
| relativistic | 6 | 50.1 | 32.8 | -4.7 (+7.1 / -10.9) | 2 / 4 / 0 / 0 | -4.7 | 0 / 6 / 0 / 0 |
| Planck | 6 | 37.5 | 28.1 | +1.5 (+7.0 / -5.5) | 5 / 1 / 0 / 0 | +1.6 | 5 / 1 / 0 / 0 |
| competitive | 6 | 28.1 | 38.4 | +15.9 (+8.6 / +7.8) | 6 / 0 / 0 / 0 | +18.0 | 6 / 0 / 0 / 0 |
| Bateman | 6 | 26.1 | 19.2 | -3.4 (+0.8 / -3.8) | 0 / 5 / 1 / 0 | -3.4 | 0 / 5 / 1 / 0 |

(truth bits = `bits(S)` of the best-scoring truth form under v2's Kraft code; MAP bits are the recorded MAP's. lev/lpr in nats.)

Totals over the 45 misses: recorded MAP: 24 search, 15 prior, 5 likelihood, 1 tie. Fresh rerun MAP: 11 search, 17 prior, 5 likelihood, 12 tie.

## Per equation
- **Hill n=2, Hill n=3, Monod (13 misses): stale rows.** Recorded MAPs were wrong structures (`exp: cos(ln x) + ln x`, `exp: exp(c x) + x` ...) with lp 1-4 nats below the truth; the 11f35fc code lands on the truth in 12 of 13 (tie) and the score is not at issue. One residual prior miss: Hill n=3, 5% noise, seed 0 (MAP `exp: exp(c x)` at 10.8 bits beats the 17.8-bit truth by 1.2).
- **Competitive inhibition (6): pure search failure, large gap.** Truth beats the MAP by 8-30 nats in every run (lev +3 to +22, lpr +5 to +15: the MAPs are 34-47 bit multi-root models). The truth tree `div(x, add(x, sh(sc I)))` has depth 4: not in the pool, not in the screen, outside the prior proposal's depth budget (DMAX = 3). The only way to reach it is a chain of `edit`/`wrap`/`indep` steps through worse states. A deeper pool or DMAX = 4 fixes it.
- **Planck (6): search miss by ~2 nats, prior bill 5.5.** Truth lev is +5 to +8 better than the MAP, lpr -5.5 (37.5 bits vs 28 for the MAP `exp: div(x1,x2) + ln x1 + ln x2`); net +1.5 median (5 search, 1 prior misses). The pure-EML form `x^3/eml(x/T, eml(1,1))` (depth 3) is inside the prior-proposal support but not in the pool; the `c + exp` form is depth 4. In one rerun (seed 1/2 at 1%) the fresh MAP is far worse (-40 nats) than the recorded one, so v2 is inconsistent across runs on this target.
- **Relativistic (6): prior miss.** Truth fits much better (lev +3 to +14) but costs 50 bits against 28-35, so lpr -9 to -12 and net -1.5 to -9 against the fresh MAPs (6/6 prior misses; 2 stale rows have the MAP below truth). The truth tree has depth 7 and is outside everything the proposals can build in one move.
- **Haldane (6), logistic (2), Bateman (6): prior/likelihood misses, small gap.** d = -2 to -9 nats for Haldane and Bateman, -1.1 / -1.2 for logistic (cheapest form). Truth bits 27.6 / 19.7 / 26.1 vs MAP bits 16-19. lev is within about +-3 of the MAP: 1% noise has lev +1 to +3 for the truth (prior misses), 5% noise lev -2 to 0 (likelihood misses: a cheap 2-3 term smooth model is as good a fit). Haldane's truth was visited in all six reruns, so search is not the problem there.

## Single-move reachability from the MAP
Computed from the support of each proposal (informed/block need pool trees; indep/screen need pool or prior-support trees; edit via `qedit`, wrap via insert/remove of one unary/sc/sh node) against the fresh MAP with every constant freed. In 12 runs the fresh MAP already is the truth (Hill, Monod: trivially "reachable"). Of the other 33 runs the truth is **never** one move away from the MAP: it always differs in K and in the tree (competitive, Planck, relativistic, Haldane, logistic, Bateman, plus Hill n=3 at 5% seed 0), so no single proposal connects the MAP to the truth. Reaching it takes at least two moves, one of which goes through a worse state when truth < MAP anyway.

## Reading
- **Search misses (truth > MAP):** competitive (6/6), Planck (5/6), and the stale Hill/Monod rows. Fixable by pool/DMAX depth (competitive) and a Planck-aware node (eml(., e) for exp - 1).
- **Prior/likelihood misses (truth < MAP):** Haldane, logistic (barely, -1.2), Bateman, relativistic. Searching harder will not help; the target prefers a 16-19-bit multi-root surrogate over a 26-50-bit exact formula by 1-9 nats. For Haldane the truth costs ~10 more bits than the surrogate, each constant in a constant-bearing node is also charged 1/2 log N in lev.
- Planck and competitive would be recovered by search alone; relativistic, Haldane, logistic and Bateman would not even with perfect search.

Caveats: 45 runs, constants of the truth fitted by LM from two starts (a poor local optimum would understate the truth); a form with another constant parametrisation could score slightly higher; the reproducibility problem above affects the "recorded" columns only.

## Recovery vs N (prior misses; Michaelis-Menten as control)
`n_scaling_v2.py` -> `results/n_scaling_v2.jsonl`, `figures/n_scaling_v2.png` (ugly: one panel per equation x noise, truth lp - MAP lp against N on a log axis, symlog y, black star = recovered). v2 at 11f35fc, N in {50, 100, 300, 1000, 3000, 10000}, noise 1% / 5%, seeds 0-2, generating (normal) noise; truth scored as in the table above (best form; logistic as `inv(c + exp(a t))`). 168 of 180 runs: **relativistic at N = 3000 and 10000 is missing**, v2's library (p = 3) takes >14 GB at N = 3000 and is OOM-killed even alone on this 15 GB machine. N = 10000 runs of the other targets only fit one process at a time.
"Crossover" = smallest N from which the truth is chosen (d_lp >= 0 or recovered) at every larger N; interpolated log-linearly in d_lp where the grid brackets a sign change, else the bracketing interval.

| equation | noise | recovered / 3 at N = 50, 100, 300, 1000, 3000, 10000 | median d_lp at the same N | crossover N per seed |
|---|---|---|---|---|
| relativistic | 1% | 0 / 0 / 0 / 0 / 0 / 0 | -12.7 / -9.7 / -1.5 / -2.2 / +nan / +nan | >1000, >1000, >1000 |
| relativistic | 5% | 0 / 0 / 0 / 0 / 0 / 0 | -14.3 / -9.8 / -5.9 / +4.4 / +nan / +nan | 689, 672, 411 |
| Haldane | 1% | 0 / 0 / 0 / 2 / 3 / 3 | -9.2 / -5.9 / -3.8 / +0.0 / +0.0 / +0.0 | (300,1000], (300,1000], (1000,3000] |
| Haldane | 5% | 0 / 0 / 0 / 0 / 0 / 2 | -9.0 / -8.5 / -7.7 / -5.6 / -1.5 / +0.0 | (3000,10000], (3000,10000], >10000 |
| logistic | 1% | 0 / 0 / 3 / 3 / 3 / 3 | -1.4 / -2.1 / +0.0 / +0.0 / +0.0 / +0.0 | (100,300], (100,300], (100,300] |
| logistic | 5% | 0 / 0 / 0 / 3 / 3 / 3 | -2.8 / -2.9 / -1.1 / +0.0 / +0.0 / +0.0 | (300,1000], (300,1000], (300,1000] |
| Bateman | 1% | 0 / 0 / 0 / 0 / 0 / 0 | -inf / -7.7 / -2.8 / +3.3 / +14.6 / +28.1 | 613, 448, 521 |
| Bateman | 5% | 0 / 0 / 0 / 0 / 0 / 0 | -inf / -8.5 / -5.2 / -3.4 / -3.2 / +7.9 | 4295, 2543, 4238 |
| Michaelis-Menten | 1% | 1 / 3 / 3 / 3 / 3 / 3 | -1.0 / +0.0 / +0.0 / +0.0 / +0.0 / +0.0 | <=50, (50,100], (50,100] |
| Michaelis-Menten | 5% | 0 / 3 / 3 / 3 / 3 / 3 | -1.6 / +0.0 / +0.0 / +0.0 / +0.0 / +0.0 | (50,100], (50,100], (50,100] |


Reading (d_lp = truth - MAP: negative = the target prefers the MAP):
- **Michaelis-Menten (control):** recovered at N >= 100; at N = 50 the MAP is a surrogate within 1-2 nats. The control behaves as it should.
- **logistic:** with the cheapest truth form the miss is small (about -1 to -3 nats at N <= 100) and disappears by N = 300 (1%) / 1000 (5%): recovered 3/3 from there. At small N a smaller surrogate is the right Bayesian answer.
- **Haldane:** the truth takes over between N = 300 and 3000 at 1% noise (recovered 2/3 at 1000, 3/3 from 3000) and between 3000 and 10000 at 5% (recovered 2/3 at 10000). Here the gap shrinks steadily with N (-9 at N = 50, -4 at 300 at 1%): a correct small-N Bayesian preference for a cheaper surrogate, not an error.
- **relativistic:** at 5% the truth overtakes at N ~ 400-700 (d = +4.4 at 1000) but is still *not recovered* up to 1000. At 1% d = -2 at N = 1000 (lev gain +7 vs prior -9) so the crossover is beyond 1000 (about 1000-2000 by extrapolating the lev gain; not measured). So relativistic is a prior miss only for small N; once the truth wins on score the sampler does not find it (the tree has depth 7, see the score-gap section).
- **Bateman:** the truth overtakes at N ~ 450-600 (1%) and ~ 2500-4300 (5%), and by N = 10000 leads by +28 (1%) / +8 (5%) nats, **yet is never recovered at any N**: after the crossover this is a pure search miss (truth lp 25348 vs MAP 25317 at N = 10000, 1%). The truth is in the pool and the screen, so the failure is in how the chains move to it: the MAP is a 3-root `exp:` surrogate, and the truth (two `exp(c t)` roots, or `exp - exp` in one) is not one move away.
- Overall: Haldane, logistic and the 5% relativistic misses at small N are the correct Bayesian answer (the truth costs more bits than the data pay for). Bateman and, past its crossover, relativistic are search failures; the prior is not what stops them at large N.

## Determinism check
`determinism_v2.py` runs one classic row (generating noise, seed = the row's seed). 5 rows (Planck 1% s2 and s0, Hill n=2 1% s0, Bateman 1% s0, competitive 1% s1) run twice concurrently in separate processes and once more with `PYTHONHASHSEED=7 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`: **all three runs of every row give the identical MAP (same lp to 3 decimals, same key).** So v2 at 11f35fc is deterministic given the seed; hash order, BLAS thread count and process scheduling are not sources of randomness (no time-based seeds: chains use `default_rng((seed, chain, temperature))`, the library uses `default_rng(0)` and `default_rng(len(out))`).
The mismatch with results/v2_classic.jsonl has a different source: the file was produced by the **previous commit's code**. Running the same three rows that disagreed (Planck 1% s2, Hill n=2 1% s0, competitive 1% s1) with a42779f reproduces the file exactly (lp -154.909 / 637.121 / 612.046 and the file's keys), while 11f35fc gives -195.3 / 640.949 / 614.722. The 11f35fc edits to graph_eml.py / bench_unified.py (inv(c + G) wrapper, constant wrap moves, polish) changed the trajectories; the file was committed in 11f35fc without being regenerated. To compare with the file use a42779f, or regenerate it.

## v2 + deep moves (origin/deep-search `deep_moves.py`) on the confirmed search failures
`deep_n_v2.py` (worktree of origin/deep-search; its graph_eml.py is the same as 11f35fc), `results/deep_n_v2_s40.jsonl` (40 sweeps, v2's default) and `results/deep_n_v2_s150.jsonl` (150 sweeps). Each job runs v2 alone (`G.MOVES`) and v2 + deep (`deep_moves.MOVES`: deep, deep2, factor at the branch's default weights) from the same seed, same data, 4 chains x 2 temperatures. d_lp = truth lp - MAP lp (positive: the target prefers the truth, so a miss is search); secs are per mode; RSS is the peak of the whole job process (both modes).

| target | N | v2 recovered | v2+deep recovered | d_lp v2 (3 seeds) | d_lp v2+deep (3 seeds) | secs v2 / v2+deep (40 sw; 150 sw) | peak RSS |
|---|---|---|---|---|---|---|---|
| Bateman 1% | 3000 | 0/3 | 0/3 | +14.6, +20.9, +14.2 (150 sw: +13.8, +20.9, +14.0) | +14.6, +20.9, +16.1 (150 sw: +14.6, +20.9, +14.2) | 26 / 28 (40 sw); 65 / 63 (150 sw) | 4.1 GB |
| Bateman 1% | 10000 | 0/3 | 0/3 | +30.7, +28.1, +24.1 (identical at 150 sw) | identical to v2 (same MAP lp, to the digit, at 40 and 150 sw) | 94 / 97 (40 sw); 201 / 190 (150 sw) | 13.0-13.1 GB |
| relativistic 5% | 1000 | 0/3 | 1/3 (seed 0) | +9.3, +11.3, +23.5 (150 sw: +7.9, +4.7, +3.9) | 0.0, +5.5, +13.9 (150 sw: 0.0, +0.5, +13.9) | 18 / 22 (40 sw); 35 / 49 (150 sw) | 7.0-7.1 GB |
| relativistic 5% | 3000 | - | - | - | - | **OOM**: 3/3 killed after ~13 s at 14.0 GB peak RSS; skipped | >= 14.0 GB |

- **Bateman: the deep moves do nothing.** At N = 3000 and 10000 the truth leads the MAP by 14-31 nats and stays unrecovered with and without the deep moves, at 40 and at 150 sweeps (v2+deep lands on the same MAP lp as v2 at N = 10000, three seeds; at N = 3000 it differs by < 2 nats). The MAP stays the 3-root `exp: ... ln(c + exp(c t) + inv t) ...` surrogate. At N = 10000 the posterior prefers the truth by ~30 nats and no kernel reaches it, even when given 4x the sweeps. The truth (two roots `exp(c t)` with different rates, or `exp(c t) - exp(c' t)` in one) is not a deep-move neighbour of the surrogate; the branch's own note flags the "two copies of exp(c t) at default constants start at the same c and score -inf" hole, which this reproduces as a search barrier at large N.
- **Relativistic 5% at N = 1000: partial.** The deep moves recover seed 0 (`div(x1, sqrt(sub(1, sq(div(x2, x3)))))`, the exact form) and close the gap on seed 1 (+11.3 -> +5.5 at 40 sweeps, +0.5 at 150 sweeps); seed 2 stays 14 nats short at 150 sweeps (v2 alone: +3.9, so deep moves ended worse in that run: a chain-to-chain variance, not a trend). 1/3 recovered, v2 alone 0/3.
- **Relativistic 5% at N = 3000: not run, OOM.** v2's library at p = 3 reaches 14.0 GB peak RSS in about 13 s (all three seeds killed, status 9) on this 15 GB machine; skipped as instructed. For reference, N = 1000 peaks at 7.0 GB, so the library is roughly linear in N (about 7 GB per 1000 rows at p = 3).
- Time cost of the deep moves is small (+5-30%) at these N because the fast scores use <= 100 data rows.
