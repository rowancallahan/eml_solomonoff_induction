# Where the time goes: profile of the regression-move version (synthesis f258d6a)

Measurement only; nothing in the code under test was changed. `tools_speed/profile_run.py` wraps its functions from outside and counts exclusive wall time per class.
Budget .92 x 600 x 1.37 s (600 reference seconds on this host), 4 runs side by side, one thread each, max_gb 3.5 (real sets 6). Rows: `results/speed/profile_f258d6a.jsonl`.
Data: 4 sets with p > N (2 core_linear cells, 2 nonlinear truths), 2 of the p = 1000 series, 4 grid runs with p 2-10 and N 300-1000, 2 with N = 10,000 (seeds 770,000 / 770,001), 2 real sets (airfoil, concrete).

| data | N | p | ref s | pool | exact fits | fast scores | deep | regression move | noise model 2 | best first reached | peak MB | fits per state | ms per fit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lin:n100_p500_s5_snr5_xind_beq_ehet:700242 | 100 | 500 | 85 | 0% | 36% | 20% | 2% | 42% | 0% | 59% | 188 | 3.0 | 5.7 |
| n10k:B | 10000 | 8 | 553 | 1% | 91% | 0% | 0% | 7% | 0% | 60% | 616 | 5.9 | 157.4 |
| real airfoil_self_noise | 862 | 5 | 552 | 0% | 83% | 1% | 2% | 14% | 50% | 48% | 1001 | 4.1 | 57.9 |
| p1000:8:200 | 200 | 1000 | 55 | 17% | 9% | 28% | 3% | 42% | 0% | 26% | 330 | 1.7 | 2.6 |
| p1000:1:200 | 200 | 1000 | 157 | 0% | 7% | 20% | 2% | 71% | 62% | 17% | 350 | 1.9 | 1.7 |
| lin:n50_p1000_s3_snr5_xind_beq_enorm:700001 | 50 | 1000 | 5 | 1% | 7% | 11% | 0% | 80% | 0% | 2% | 148 | 1.4 | 1.4 |
| nonlin:500:700001 | 200 | 500 | 67 | 8% | 16% | 11% | 0% | 64% | 0% | 50% | 268 | 2.9 | 4.0 |
| nonlin:1000:700001 | 200 | 1000 | 57 | 10% | 17% | 15% | 1% | 57% | 0% | 41% | 301 | 2.6 | 3.9 |
| classic:competitive inhib. 2 S/(0.5(1 + I/0. | 300 | 2 | 78 | 13% | 46% | 5% | 4% | 31% | 61% | 22% | 737 | 4.3 | 8.8 |
| new_forms:N27 travelling wave / 0.05:2 | 300 | 2 | 231 | 3% | 79% | 2% | 3% | 13% | 0% | 100% | 807 | 4.8 | 48.9 |
| odd:x1^2*x2-x3:1 | 1000 | 10 | 82 | 2% | 37% | 8% | 2% | 50% | 0% | 30% | 428 | 3.2 | 11.0 |
| autofe:gravity:0 | 1000 | 5 | 109 | 1% | 36% | 12% | 3% | 47% | 50% | 22% | 589 | 2.9 | 8.2 |
| n10k:A | 10000 | 5 | 552 | 1% | 88% | 1% | 0% | 10% | 50% | 50% | 559 | 5.9 | 150.0 |
| real concrete_compressive_strength | 575 | 8 | 552 | 0% | 52% | 4% | 5% | 38% | 50% | 100% | 1812 | 3.7 | 15.7 |

Columns: shares of the whole fit (both noise models). "exact fits" = `Model.fit` (LM and the closed-form fits); the bookkeeping around them (state, score, starts) is < 1.5 % everywhere and polish < .5 %.
"noise model 2" = share of the whole time spent in the second noise model (run when y > 0). "best first reached" = time at which the reported model's best score before polish was first scored, as a share of the whole fit
(first model's time included when the second is the one reported). "fits per state" = calls of `Model.fit` per scored structure; "ms per fit" on this host.

## Reading

1. Two regimes. N <= 1000 with large p: the regression move takes 42-80 %, fast scores 11-28 %, exact fits 7-36 %. Large N or hard constants (N = 10,000; airfoil; travelling wave): exact fits take 79-91 %.
2. Deep moves are 0-4 % everywhere: nothing to gain there. Pool building is 0-17 % (large only at p = 1000 when a second pool is built).
3. Four of 14 runs hit the limit: both N = 10,000 sets and airfoil score only 742-2625 structures in 600 s because one fit costs 58-157 ms; concrete (p 8, K = 10 roots in the answer) scores 6878 at 16 ms a fit, its best score still improving at the end (regression move 38 %, exact fits 52 %). The other 10 stop on their own after 5-231 s.
4. The best score is first reached at a median of 44 % of the run (2-100 %). The rest is confirmation: further sweeps until the chains agree, the expanded stage, and the second noise model.
   Cutting confirmation is not MAP-neutral (it is how the search knows it can stop), so it is not in the list below.
5. Peak memory 148-1812 MB (concrete).

Function level (cProfile, one fit each, own runs; `results/speed/profile_f258d6a_cprofile_*.txt`):
- p = 1000 (x12^2 set, N 200): `Peel.solve` 29 % cumulative (its inner `add` 20 %, `pinv` 8 %), `Model.tables` 15 %, `variants` 7 %, `ev` 4 %, `pre` 3 %, `pairs` 3 %.
- small p (p 6, N 1000): `Peel.entry` 68 % cumulative, of it `Peel.solve` 66 %, its `add` 49 %, `pinv` 22 % (322,667 calls, each of a matrix of at most 6 x 6, with an SVD); LM (`_lmder`) 21 %, of it the difference Jacobian 9 % and `ev` 4 %.

## The 5 largest savings that leave the MAP unchanged (estimates, not measured)

| # | change | where it applies | estimated saving of the whole fit | MAP unchanged because |
|---|---|---|---|---|
| 1 | `Peel.solve`: keep a Cholesky / QR factor of the chosen columns and update it when one index is added or removed, in place of `np.linalg.pinv(C[S])` for every candidate set; keep the Gram columns `G` between calls on the same residual space | every set where the regression move is large | 20-30 % at small p (add is 49 %, of it pinv + its SVD 22 % and the products around it), 10-15 % at p >= 500 | same numbers up to rounding; only an argmin tie could differ, so check identity of MAP and lp on sanity / classic |
| 2 | exact fits: analytic derivative of a tree in its constants (one forward pass gives value and derivatives) in place of one extra `ev` of the tree per free constant in every Jacobian call; the residual derivative in closed form per noise model in place of a second `res` call | the 3 runs at the limit and travelling wave (LM 79-91 %), 36-46 % elsewhere | about 1 / 3 of the LM time: 25-30 % at N = 10,000 and on airfoil, 10-15 % at small p | LM runs to tol 1e-9; derivative changes of 1e-7 relative move the optimum below the 1e-6 rule; to be verified as "final scores equal to 1e-6" |
| 3 | the NST = 4 fixed starts of a structure: run them to a loose tolerance first, finish only one start per distinct optimum to 1e-9 | wherever fits per state is 3-6 (all but the p = 1000 sets) | up to 40 % of the LM time when starts fall into the same basin: 10-35 % of the fit at large N | the score of a structure is the best of its starts; starts that agree to 1e-4 in the constants and in the score reach the same optimum. Not provable in general, so it needs the identity check before it goes in |
| 4 | fast scores at large p: `Model.tables` rebuilds the pair table for every block move (696 calls = 15 %); cache it per (top, rest of the state) and reuse the Gram blocks | p >= 500 | 5-10 % there, about 0 at small p | pure memo of a deterministic function |
| 5 | pool: columns and fingerprints (`variants`, `fkey`: 11 %) are recomputed when the pool is rebuilt for the expanded stage and for the second noise model's stages; reuse entries already evaluated on the same X | p = 1000 (pool 10-17 %), small elsewhere | 5-10 % at p = 1000 | the pool depends on X only (the library memo already relies on this) |

Together, as a rough bound: 30-45 % at small p, 25-35 % at p = 1000, 40-55 % at N = 10,000. None of these changes how many structures must be scored.

Not in the list:
- The second noise model costs 50-62 % of the whole time on the 5 sets with y > 0. Under CPU-time accounting nothing MAP-neutral removes it; with two cores the two models can run side by side (same scores, wall time down by about that share, CPU time unchanged).
- N = 10,000: a fit costs 150 ms because every residual and Jacobian is a pass over all rows. Fitting on a subsample is not MAP-neutral. Items 2 and 3 are the neutral part.

## What one-framework's model would add per score evaluation

Measured on the same structures and data, `tools_speed/perscore.py`, f258d6a against one-framework head b1fffb2 (model: slopes ~ N(0, tau s2) with tau averaged over a grid; shape-code prior):

| structure | N | f258d6a ms per fit | one-framework ms per fit | f258d6a prior us | one-framework prior us |
|---|---|---|---|---|---|
| 3 linear roots | 300 | .19 | .46 | 8 | 10 |
| 1 free constant | 300 | 14.4 | 12.6 | 11 | 30 |
| 2 free constants | 300 | 14.4 | 19.0 | 18 | 66 |
| 3 linear roots | 10,000 | 1.4 | 3.9 | 5 | 13 |
| 1 free constant | 10,000 | 135 | 156 | 7 | 39 |
| 2 free constants | 10,000 | 168 | 224 | 28 | 67 |

- Evidence: f258d6a's is a closed form in the residual sum of squares. One-framework's projects the intercept out of the Jacobian, standardises the K slope columns (O(N K) and a K x K Gram, O(N K^2)), then one Cholesky of a (K + 1) x (K + 1) matrix per grid value of tau. For a linear-mean structure that is +.3 ms at N = 300 and +2.5 ms at N = 10,000 (2.4-2.8 times a very cheap fit). With free constants the LM dominates and the extra is 0-30 % (my timings of those rows include failed starts and are noisy; one came out faster).
- Prior: the shape code costs 10-70 us against 5-30 us: negligible next to any fit.
- Fast scores: `pre` picks the best grid value in closed form (a clip and two logs per entry in place of one log): about twice a term that is 3 % of the run.
- Net estimate for the combination: +5-15 % of the whole fit where linear-mean structures dominate the exact fits (large p, the shallow stage), under +10 % elsewhere. Item 2 above would not change it; a rank-one update of the standardised Gram across the tau grid would remove most of it.

## Identity check for the optimisation (fixed now, before any change)

Each of the savings 1, 2, 3 goes in on its own and is accepted only if, on the fixed sets of `tools_speed/identity_sets.tsv`, the reported equation (key) is the same and its score agrees to 1e-6 with the reference, for both noise models where two are run, without a time budget (a budget makes the answer depend on speed).
The sets: 40 development sets of the grid (suite, case, seed as in `grid_mae.data`: classic 10, fair_term 5, new_forms 6, wide 3, autofe 4, odd 4, poisson 1, random 7 with seeds below 900,000) and 5 of the p = 1000 series (`p1000.data(k, n)`: k, n in the last 5 lines). No holdout seed, no VAL row.
They cover: runs that stop early and runs near the limit, one and two noise models, a MAP with a pole inside the box (centripetal 0.01 seed 0), a former non-finite answer (rand 98), p from 2 to 1000.
Reference answers: to be written once, with the merged version the owner settles on, to `results/speed/identity_reference.jsonl` (key, lp, logZ per noise model, rule noise) before the first optimisation commit. Not run yet: no merged commit exists.
