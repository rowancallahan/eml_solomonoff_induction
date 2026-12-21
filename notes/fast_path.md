# Fast path: adaptive depth with early stopping (branch fast-path)

Branch `fast-path` = graph-v2 fa6b1a6 + deep-search merged. Code: `graph_eml.fast` and three changes in `graph_eml.run` (+30 lines net in
graph_eml.py, now 372 lines); suites `odd`, `hard`, `fullcheck` in `bench_unified.py`; tables and the plot from `fast_report.py`.
Results: `results/fast_{linreg,classic,odd,sanity,hard,fullcheck}.jsonl`, `figures/fast_path_time.png`. `bench_unified.fit1` now calls `G.fast`.
Reproduce: `SHARD=k/n python bench_unified.py SUITE > results/fast_SUITE.jsonl` (OMP_NUM_THREADS=1), then `python fast_report.py`.

## What it does

Same posterior p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise); same exact scores; only the order of the search changes.

1. **Shallow chains.** Pool = leaves + pairwise products x_a·x_b (graph-linear's special case). For p ≤ 12 all pairs; for p > 12 leaves first,
   then pairs among the inputs the chains use plus the 100 pairs (over all inputs) with the largest correlation with each chain's residual,
   on ≤ 200 rows. One temperature, informed add / delete / swap moves only. Under normal noise with top 0 these scores are closed form.
2. **Early stop** (also used in step 4). A stage ends once the modal cold state over the last M sweeps is the same in every chain and no chain
   found a better state in those M sweeps. Odd chains start at the empty graph, even chains at the greedy path's best prefix (p > 12)
   or the screen's best state, so agreement means chains that started from opposite sides met.
3. **Expansion check.** Exact scores of: the shallow MAP plus each of the 30 best deeper roots of the full v2 pool (ranked by fast score),
   the MAP with its exp top flipped, and every product root grown by one factor x_j (as an extra root, or replacing that root).
4. If any of these beats the shallow MAP by **T = 3 nats** (BF ≈ 20), run full v2 on the same model (its cache and pool are kept) with
   early stop. Even chains start at the best deeper state if it beats their usual start.
   Otherwise return the shallow result. The answer is always the best state scored, as before.

Fixed once: LIN grammar, M = 10 sweeps, T = 3 nats, 30 check roots, 100 screened pairs on 200 rows, 40-sweep cap per stage.
None was tuned per benchmark. Two parts of the check were added after first results. (a) A bug: the check first ranked leaves too,
so it scored no deeper state on linreg. (b) Growing a product root by one factor was added after the first odd-term run missed lin+x1x2x3.
Both changes are generic (not keyed to a suite), and every suite was rerun after them.

Other changes to v2 that also affect full runs: the pool screen keeps every shallow tree; the p > 12 second stage gets a fresh
greedy path on the larger pool (an even chain moves there if it is better); the library is memoised per model.

## What is approximate

- **The prior and the scores are exact.** Every reported state is scored with the exact v2 evidence and prior. The fast path changes which
  states get scored and when the chain stops, not the target.
- **Restriction.** If there is no expansion, the chain only moves on the shallow subspace in the pool, plus ~30-100 deeper states the
  check scores. Everything else gets zero visits, although its prior mass is not zero.
- **Truncation.** Early stopping cuts the chain at a time that depends on the data. Chains that agree are a heuristic, not proof of
  convergence. Masses and visit frequencies are over scored states only, as in v2.
- **Deep-mass check.** `deep_mass` = posterior share of the deeper states the check scored. `fullcheck` compares it with a full v2 run
  on the same data (table below). The MAP was the same in 12/12 regimes. The fast path misses 0.01-24% of the mass the two runs found
  together. `deep_mass` **underestimates** the deeper part: by ~10x at N = 2000 and by 1000x at N = 50, p > n. At N = 50 the
  missing mass is tied-coefficient linear models (`sub(x_a, x_b)`, i.e. β_a ≈ −β_b: 10-23% of the posterior). They sit outside the
  LIN grammar, so they are linear models in function space that the fast path never visits.

## Linear regression (bench_linreg, 12 regimes x 5 seeds, normal noise, 2 chains)

| regime | fast exact | fast s (median / max) | expanded | max deep mass | v2 fa6b1a6 exact | v2 s | graph-linear exact (s) |
|---|---|---|---|---|---|---|---|
| p100 | 5/5 | 2.0 / 2.7 | 0 | 0.0003 | 5/5 | 35.6 | 5/5 (0.2) |
| p250 | 4/5 | 3.8 / 3.9 | 0 | 0.0004 | 4/5 | 49.6 | 4/5 (1.2) |
| p500 | 5/5 | 4.0 / 4.5 | 0 | 0.0006 | 5/5 | 62.1 | 5/5 (5.7) |
| p1000 | 5/5 | 13.2 / 14.1 | 0 | 0.001 | 5/5 | 93.3 | 5/5 (64) |
| p100_int | 5/5 | 1.7 / 1.9 | 0 | 0.0004 | 5/5 | 31.6 | 5/5 (0.4) |
| p250_int | 4/5 | 3.5 / 4.3 | 0 | 0.0004 | 4/5 | 44.2 | 4/5 (1.7) |
| p500_int | 5/5 | 4.3 / 4.5 | 0 | 0.0006 | 5/5 | 59.2 | 4/5 (7.0) |
| p1000_int | 5/5 | 14.6 / 17.0 | 0 | 0.001 | 5/5 | 88.9 | 4/5 (75) |
| p500_n50 | 5/5 | 0.9 / 1.2 | 0 | 9e-05 | 5/5 | 13.7 | 5/5 (30) |
| p1000_n50 | 5/5 | 1.4 / 2.9 | 0 | 5e-05 | 5/5 | 15.0 | 5/5 (59) |
| p500_n50_int | 3/5 | 1.8 / 2.5 | 0 | 0.07 | 0/5 | 8.6 | 5/5 (33) |
| p1000_n50_int | 0/5 | 0.7 / 2.5 | 0 | 4e-05 | 0/5 | 8.4 | 3/5 (42) |
| **total** | **51/60** | 0.7-14.6 | 0/60 | | 48/60 | 8-93 | 54/60 |

(graph-linear numbers from its notes/linreg.md; same simulator and criterion.)

- Speed: 1-15 s per run, 7-17x faster than v2, and faster than graph-linear at p ≥ 500 and at N = 50.
- Exact support: 51/60, against v2's 48 and graph-linear's 54. All 3 extra losses against graph-linear are p > n with an interaction.
  **These are search failures, not score failures.** The truth scores 7-15 nats above the MAP found. Neither the 5 leaves nor the product
  alone beats the empty graph, so the truth needs a jump of up to 6 roots. Both chains agree on the wrong state, so the early stop fires
  at 20 sweeps. Tempering (2-3 temperatures) and a toggle of {x_a, x_b, x_a x_b} did not help (tested on 4 runs, removed).
  graph-linear gets them with a different prior (BB(1, p), cheaper leaves) and a compound move.
- No linreg run expanded, which is correct: the truth is shallow. p250 seed 4 has one false positive (same as v2 and graph-linear).

## Must-pass sanity (linear p = 3/5/10 sparse/dense, power laws; 10 seeds each)

80/80 passed, 80/80 exact roots (v2: 80/80, 80/80). Median 2.4 s against 10.2 s. The 20 power-law runs expand (ln roots are deeper than LIN)
and the 60 linear runs do not. Linear p = 3 takes ~6 s: for p ≤ 12 the check builds the full v2 pool (level 2 at p ≤ 4) so that a later expansion can reuse it.

## Classic (40 targets x 2 noise levels x 3 seeds, N = 300)

Recovery is **the same, run by run**, as v2 fa6b1a6 on all 240 runs: 205/240 with the generating noise, 204/240 under the domain rule.
Median time for both noise fits: **8.5 s against 10.6 s**; total time is 23% lower. The 228 expanded runs stop the deep phase at 10-14 sweeps
on most targets instead of 40. The shallow phase costs < 1 s but usually runs the full 40 sweeps on nonlinear data (chains do not agree).
12 runs (potential m g h, Q10) never expand and are recovered by the shallow phase alone. Per-target table: `python fast_report.py`.
Misses (relativistic, Planck, competitive inhibition, Bateman, Haldane, logistic 3/6, Hill n=3, Doppler) are exactly v2's.

## Odd-term suite (bench_odd from bl-tabpfn, p = 10, N = 1000, 5% noise, 2 seeds; recovery on the noiseless train box)

| truth | fast | fast s (both fits) | expanded | v2 fa6b1a6 | v2 s |
|---|---|---|---|---|---|
| lin+1.5x1x2 | 2/2 | 4.0 | 0/2 | 2/2 | 42 |
| lin+x1x2x3 | **2/2** | 41 | 2/2 | 0/2 | 155 |
| x1/x2+x3 | 2/2 | 6.2 | 2/2 | 2/2 | 25 |
| exp(.5x1)+x2x3 | 2/2 | 15 | 2/2 | 2/2 | 29 |
| ln(x1)*x2 | **0/2** | 43 | 2/2 | 1/2 | 23 |
| x1^2*x2-x3 | 2/2 | 54 | 2/2 | 1/2 | 119 |
| x1x2/x3^2 | 2/2 | 10 | 2/2 | 2/2 | 18 |
| 3lin+2inter | 2/2 | 4.5 | 0/2 | 2/2 | 48 |
| **total** | **14/16** | median 10 | 12/16 | 12/16 | median 35 |

(v2 column: bl-tabpfn's results/fm_tabpfn_odd_v2.jsonl, domain rule. Same data, different session load.)
- Gains: lin+x1x2x3 (from the product-growth check plus the warm start), and x1^2*x2-x3 seed 0.
  Loss: ln(x1)*x2 seed 1, a search failure. The truth `mul(ln x1, x2)` scores 44 nats above the MAP found
  (`cos x1 + 1/x1 + cos(x1)·x1·x2 + ln(√x1)·x2`). The chains did not agree, so the full 40 sweeps ran. v2 found it in 1 of 2 seeds by chance.
  With 2 seeds per truth, ±1 run is within noise.
- Linear and interaction truths (lin+1.5x1x2, 3lin+2inter) never expand: 4 s instead of 42-48 s.

## Deep moves: recovery vs time on the 7 hard classic targets (6 runs each)

deep_moves.py (`SWEEPS=S python deep_moves.py bench|diag`, 3 processes), v2 moves alone vs v2 + deep moves, at 40 / 80 / 120 sweeps:

| target | v2 40 | +deep 40 | v2 80 | +deep 80 | v2 120 | +deep 120 |
|---|---|---|---|---|---|---|
| relativistic | 0/6 (15 s) | 2/6 (33 s) | 0/6 (19 s) | 2/6 (40 s) | 0/6 (26 s) | 2/6 (54 s) |
| Planck | 0/6 (16 s) | 1/6 (36 s) | 0/6 (21 s) | 1/6 (46 s) | 0/6 (28 s) | 1/6 (62 s) |
| Bateman | 0/6 (6 s) | 0/6 (17 s) | 0/6 (8 s) | 0/6 (22 s) | 0/6 (11 s) | 0/6 (28 s) |
| competitive inhib. | 0/6 (12 s) | 2/6 (31 s) | 0/6 (15 s) | 3/6 (40 s) | 0/6 (22 s) | 4/6 (57 s) |
| Haldane | 0/6 (5 s) | 0/6 (14 s) | 0/6 (8 s) | 0/6 (21 s) | 0/6 (11 s) | 0/6 (30 s) |
| damped | 6/6 (7 s) | 6/6 (19 s) | 6/6 (9 s) | 6/6 (24 s) | 6/6 (13 s) | 6/6 (34 s) |
| distance | 6/6 (10 s) | 6/6 (20 s) | 6/6 (11 s) | 6/6 (22 s) | 6/6 (13 s) | 6/6 (29 s) |
| **total** | 12/42 (10 s) | 17/42 (24 s) | 12/42 (13 s) | 18/42 (31 s) | 12/42 (18 s) | 19/42 (42 s) |

The fast path with the deep moves in its expanded phase (`python bench_unified.py hard`, ≤ 40 sweeps, early stop) recovers **18/42 in 17 s per run**.
By target: relativistic 2, Planck 1, Bateman 0, competitive 2, Haldane 1, damped 6, distance 6.
That is about the same recovery as deep at 80 sweeps (18/42, 31 s), at roughly half the time. Haldane 1/6 is new: the deep-search runs never got it.
On these targets the deep phase never stops early (median 40 sweeps), because chains on hard posteriors do not agree.
The deep moves are **not** in the headline fast path: they were not run on the full classic suite, so "no regression" with them is not shown.

## Full v2 vs fast path on linreg (seed 0; `python bench_unified.py fullcheck`)

| regime | same MAP | mass only full v2 scored | of it deeper | fast estimate (deep_mass) | fast s | full v2 s |
|---|---|---|---|---|---|---|
| p100 | yes | 0.0031 | 0.0022 | 0.00029 | 1.8 | 36 |
| p250 | yes | 0.0073 | 0.00011 | 0.0002 | 3.3 | 59 |
| p500 | yes | 0.027 | 0.0052 | 0.00032 | 4.1 | 89 |
| p1000 | yes | 0.046 | 2e-06 | 0.0012 | 13.3 | 133 |
| p100_int | yes | 0.0046 | 0.0026 | 0.00035 | 1.8 | 52 |
| p250_int | yes | 0.007 | 0.00067 | 0.00023 | 3.8 | 73 |
| p500_int | yes | 0.024 | 0.0051 | 0.00035 | 4.4 | 100 |
| p1000_int | yes | 0.017 | 5e-06 | 0.0013 | 14.0 | 131 |
| p500_n50 | yes | 0.24 | 0.23 | 5e-05 | 0.8 | 16 |
| p1000_n50 | yes | 0.14 | 0.13 | 5e-05 | 2.8 | 18 |
| p500_n50_int | yes | 0.00013 | 7e-13 | 7e-05 | 1.5 | 5.6 |
| p1000_n50_int | yes | 0.029 | 0.0036 | 0 | 0.7 | 7.0 |

At N = 2000 the truncation misses ≤ 5% of the mass, mostly other shallow supports (the fast chain stops sooner and visits fewer neighbours).
At N = 50 it misses 14-24%, almost all of it in `sub(x_a, x_b)` / `add(x_a, x_b)` roots (tied coefficients). The point estimate is unaffected, but posterior
inclusion probabilities from the fast path are overconfident there. Adding add / sub of leaf pairs to the shallow grammar would cover these; not done.

## Verdict

- Must-pass sanity: 80/80, 4x faster.
- Simple data: linreg in 1-15 s with the same exact-support count as v2 (better: 51 vs 48 of 60). That is 3 short of graph-linear, on p > n with an
  interaction, where the search fails. Linear and interaction odd-term truths take 4 s instead of 42-48 s.
- Hard data: classic is unchanged run by run (205/240) at 23% less time. Odd-term is 14/16 against 12/16 (one new search failure, two new recoveries).
- Not shown: the full suites with the deep moves inside the fast path, and the wide / autofe / sanity / single / ode suites under the fast path.
- Budget: graph_eml.py is 372 lines, + bench_unified.py 242. The headline path is still over the 500-line budget, as it already was at fa6b1a6 (342 + 218).

## Deep in the headline (branch from graph-v2 2967601)

Headline = graph_eml.py 401 + bench_unified.py 99 = **500 lines**. Moves: `informed .45, block .25, wrap .1, deep .04`.
- Cut 1: wide / autofe / single / ode drivers and the sympy export moved to bench_suites.py (outside the headline; `equation` is a post hook there).
- Cut 2: `deep` compressed from deep_moves.py to about 80 lines. deep2 / factor stay optional in deep_moves.py. `python check_v2.py deepcheck`: qto equals the proposal, detailed balance holds to 4e-19, visits are within .007 of π.
- Cut 3: `edit` (subtree regrow from the prior, with lp0 / draw0 / qedit / DMAX / OPS) removed. 8 blank lines and some docstrings were shortened.
- Cut 4 (wrap reduced to the exp-top flip) was **rejected**. Classic barely changed (207 vs 209 full), but odd lost ln(x1)*x2 on both seeds, which the node wrap needs. Checked on the pre-cut code: nodeep / full / noedit recover both seeds; the flip variant recovers neither.

Classic ablation (240 runs, deep in all variants, results/fast_ablate_*.jsonl; the final code reproduces the noedit rows exactly, checked on 4 rows incl. acceptance counts):

| variant | recovered | rule | median s |
|---|---|---|---|
| graph-v2 2967601 (no deep, edit) | 207 | 206 | 16.0 |
| full (edit + deep) | 209 | 207 | 16.6 |
| **noedit = final** | **212** | **209** | 17.7 |
| flip (wrap -> exp-top flip) | 207 | 204 | 16.2 |
| both | 210 | 208 | 16.4 |

Final vs graph-v2 run by run: +5 (Doppler 5% s2, Haldane 1% s0, competitive inhib. 1% s0 / s2, relativistic 1% s0), 0 losses. Mean time 18.8 -> 20.9 s.

| suite | graph-v2 2967601 | final | note |
|---|---|---|---|
| sanity | 80/80 | 80/80 | same MAP on 80/80; median 8.2 s both |
| classic | 207 (rule 206) | 212 (rule 209) | above |
| odd | 16/16 | **15/16** | exp(.5x1)+x2x3 seed 1: MAP `mul(x2,x3) + sq(c + x1)` at lp 170.16, which beats v2's true-form MAP (170.09). The full move set (with edit) found `sqrt(exp(x1))` at 173.09. So: one edit-dependent search miss, plus a 0.07-nat near-tie in the score |
| 9-gap (score_gap_other) | 0/9 (rule 3/9) | 4/9 (rule 4/9) | G m1 m2 (1/r2 - 1/r1) 3/3, Doppler 1/1. normal(th; sig) 0/3: deep never builds it. Coulomb 0/2: never expands (the one-step check misses it) |

Honest failures: odd is one run worse than graph-v2 (traced to removing edit). The gap suite's normal(th; sig) and Coulomb are unchanged misses. Timings under 4 parallel shards.
