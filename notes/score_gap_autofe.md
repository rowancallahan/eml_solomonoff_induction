# Score gap on graph-v2's autofe misses (branch autofe)

`score_gap_autofe.py` (v2 = origin/graph-v2 at fa6b1a6, unedited; `V2_DIR=<checkout>`) -> `results/score_gap_autofe.jsonl`. Method of `score_gap_v2.py` / notes/score_gap_v2.md (graph-ablation): for each miss in
results/v2_autofe800.jsonl (`exact: false`), rerun v2 (same seed; all 50 reruns reproduce the recorded lp to 0.02), score the hand-built true graph with v2's own `Model.state`
(true feature roots, true link; free exp rate from v2's grid start and from the true value, then `polish`; best kept) and compare with the MAP. d = truth - MAP: d > 0 search miss, d < 0 the target
prefers the MAP (prior miss if lev(truth) >= lev(MAP), else likelihood miss), tie if |d| < .05. 10 misses per cell, drawn at random (seed 0) from that cell's v2 misses, 50 in all.

| cell | misses (v2 exact: v2 / autofe on same runs) | median d_lp (lev / lpr), finite | search / prior / likelihood / tie / unscorable | truth visited | median bits truth / MAP |
|---|---|---|---|---|---|
| lin+exp | 10 (0 / 1 of 10) | -5.0 (-2.0 / -2.7) | 0 / 1 / 7 / 0 / 2 | 7/8 | 37 / 31 |
| lin+ln | 10 (0 / 4 of 10) | -2.1 (-1.9 / +0.1) | 0 / 4 / 5 / 1 / 0 | 9/10 | 41 / 27 |
| lin+x1x2 | 10 (0 / 4 of 10) | -2.3 (-1.1 / -3.0) | 1 / 2 / 7 / 0 / 0 | 7/10 | 48 / 29 |
| lin+x3/x4 | 10 (0 / 8 of 10) | -1.8 (-0.8 / -2.3) | 1 / 3 / 5 / 1 / 0 | 9/10 | 48 / 42 |
| gravity | 10 (0 / 6 of 10) | -3.2 (+1.3 / -5.5) | 1 / 6 / 3 / 0 / 0 | 2/10 | 29 / 23 |

Totals (50): {'likelihood': 27, 'unscorable': 2, 'prior': 16, 'tie': 2, 'search': 3}

(`autofe exact` on these same 50 runs: 23 of 50; lin+exp 1/10, lin+ln 4/10, lin+x1x2 4/10, lin+x3/x4 8/10, gravity 6/10.)

## Reading
- **Search is not the problem: 3 of 50.** 47 of 50 are the target preferring the MAP (27 likelihood, 16 prior, 2 ties) or an unscorable truth. Median gaps are small (-1.8 to -5.0 nats); a better sampler would not change them.
- **The three search misses** (lin+x3/x4 p10 N200 SNR10: +149; lin+x1x2 p10 N1000 SNR10: +23; gravity p5 N1000 SNR2: +2.5): the truth was never scored (`visited` false) and is **not one move from the MAP** (no proposal support contains it; the differences are 3, 5 and 6 trees).
  The MAPs are 5-root surrogates (`inv(x4) + x1 + x6 + x8 + x10`, `add(c·x5, x2) + inv(c + x2 + x3) + x1·x2 + x1 + x8`). autofe gets all three right. The +149 and +23 cases are real v2 search failures at p = 10.
- **lin+exp (0/10 v2, autofe 1/10):** exp(c·x5) is in v2's pool at the needed scale (the tree `exp(sc x5)` is in the pool in all six runs checked, p = 5 and 10, N = 200 and 1000; `exp(c x_j)` for every variable, 5-10 of 167-275 pool trees), so v2 is not missing the feature.
  It picks a cheaper one-variable curve instead (`ln(x5)` x2, `cube`, `sq`, `sqrt`, `sin`, plain linear) because the truth loses on likelihood (7/8 scorable; lev -2.0 median) *and* prior (-2.7): a free rate costs a constant in lev and an `sc` node in bits (truth 37 bits vs MAP 31).
  This is the same near-equivalence that limits autofe (exp(-0.7x) on [0.5, 3] ~ ln x). In 2 runs (N = 200) v2 cannot score the truth at all (-inf: rank guard on `exp(c·x5)` with the linear `x5` root) so the truth cannot win however well it fits.
- **lin+ln (0/10; autofe 4/10):** the truth beats nothing: MAPs use `inv(x2)`, `sqrt(sqrt x2)`, `sqrt x2`, `ln(c + x2)` or drop x2 (4 prior misses at 27 vs 41 bits). 10/10 differ from the truth in the special term: v2's shallow-tree library offers many curved one-variable surrogates of ln x, autofe's library has `ln` as a cheap depth-1 term (2 bits).
- **lin+x1x2 (0/10; autofe 4/10):** MAPs usually contain mul(x1, x2) but with a different linear set (5/10), dropping a true linear term or adding a surrogate root (7 likelihood misses, 6 of them at SNR 2 where a linear term is within noise); 1 search miss (above).
- **lin+x3/x4 (0/10; autofe 8/10):** the truth often *is* the MAP's special (`div(x3, x4)`) but with a different linear set (3/10) or a shifted surrogate `div(c + x3, x4)` / `ln(c·x3 + x4)` (3.1-5.2 nats better likelihood: one more constant fits noise at N = 200, SNR 2).
- **gravity (0/10; autofe 6/10):** 6 prior misses (-2.6 to -5.0; truth 29 bits vs 23), 3 likelihood misses: v2 prefers `exp: ln(x3) + x1 + x2` or `exp: x1 + x2 + x3` (raw x1, x2 where the truth has ln x1, ln x2). The truth state was scored in only 2/10 runs, but it is not outscored by search: at SNR 2 (9 of 10 at N = 200) the data do not pay for the extra bits of the exact ln form (29 vs 23 bits); the truth is not found by search because it loses.
- **What autofe has that v2 lacks:** not a feature class (exp, ln, ratio, product, log link are all in v2's pool or prior) but (hypothesis, not tested here) (i) an exact, structure-wide prior over the linear block (beta-binomial over all 2^p subsets, one code per special term), where v2 pays per root (12-48 bit trees) so a surrogate special can undercut it, and (ii) a library restricted to the kinds the problem needs (6 kinds, specials <= 2), so fewer surrogates compete: v2's 167-301-tree pool offers sqrt(sqrt x), inv, cube, sin for the same curvature.
  v2 is better on the pure-linear truths (0.99 vs 0.91) where autofe's exp/ln specials occasionally win by noise.

Caveats: 10 of the misses per cell, drawn at random (not all); truth constants fitted from v2's own start or the true rate only (a poor optimum would understate the truth); "visited" = scored in the run's cache before the truth was built.
