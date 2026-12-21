# Score gap: the remaining graph-v2 losses (branch graph-ablation)

Method of score_gap_v2.md, code = graph-v2 b0301de (worktree, unedited), recorded rows from origin/graph-v2 results (v2_wide / v2_classic / v2_linreg).
`score_gap_other.py` -> `results/score_gap_other.jsonl`. Every unrecovered run of the six cells was scored (11 runs: wide abs noise, normal Gaussian model, seeds 0-2; Coulomb seeds 0, 1; G m1 m2 seeds 0-2; Doppler 5% seed 2; linreg p250 and p250_int seed 4).
The true graph is built by hand (several algebraic forms, best kept; constants from v2's start and from the true values, then `polish`) and scored with v2's `Model.state`. d = truth lp - MAP lp: **d > 0 search miss**, d < 0 prior miss (lev(truth) >= lev(MAP)) or likelihood miss (lev(truth) < lev(MAP)). All 11 recorded MAPs **reproduce exactly** under b0301de (rerun lp equal to the row to 0.02), so recorded and rerun columns agree.
Nothing is out of grammar: every truth is expressible and scores finite.

| cell | runs (misses scored) | truth - MAP (nats), per run | lev / lpr (median) | truth bits / MAP bits | class | truth one move from MAP? | truth in pool |
|---|---|---|---|---|---|---|---|
| wide Coulomb (abs noise) | 2 | +0.7, +3.7 | +0.9 / +1.4 | 37 / 37 | search | no | no |
| wide G m1 m2 (1/r1-1/r2) (abs) | 3 | +9.0, +11.7, +11.7 | +8.6 / +3.0 | 42 / 45 | search | no | no |
| wide normal(th; sig) (abs) | 3 | +11.7, +12.6, +20.5 | +9.9 / +2.0 | 25 / 28 | search | no | no |
| classic Doppler (5%) | 1 | +5.8 | +4.5 / +1.3 | 31 / 31 | search | no | no |
| linreg p250 | 1 | -1.9 | -7.6 / +5.7 | 131 / 142 | likelihood (spurious input) | yes: informed (delete the extra input), truth visited in the run | yes |
| linreg p250_int | 1 | -2.0 | -7.6 / +5.6 | 157 / 167 | likelihood (spurious input) | yes: informed (delete the extra input), truth visited in the run | yes |

## Per cell
- **wide normal(th; sig): search.** Truth `exp: (th/sig)^2 + ln sig` (two roots, 24.6 bits, depth 2, coefficients -1/2 and -1) beats the MAP by +11.7 to +20.5 nats on BOTH lev (+10) and lpr (+2 .. +10.5): the MAP is a worse fit and dearer, so the sampler is not near the truth. The MAP is `exp: div(x1,x2) + ln x1 + ln x2` (seeds 1, 2) and `cos(x1/x2) + ln(x1)/x2^2 + x2` (seed 0). The root `(th/sig)^2` is not in the pool (`ln x2` is); the MAP's `div(x1, x2)` differs from it by a `sq` wrap but the state also differs in K (3 roots vs 2), so it is not one move away. The MAP is the Wien-style log-linear surrogate; the truth is the same family with sq.
- **wide G m1 m2 (1/r1 - 1/r2): search by +9 to +12 nats.** Truth is a one-root 41.9-bit tree `m1 m2 (1/r1 - 1/r2)` (lev +5 .. +9, lpr +3 .. +4 better than the MAP at 45 bits `exp: exp(r1/r2) + ln(m1 m2) + ln r1`-type surrogates). Not in the pool (depth-3 tree with two binary subtrees); K differs (1 vs 2-3 roots), not a one-move neighbour.
- **wide Coulomb: search, narrow.** +0.7 (seed 0, lev -3.7 but lpr +4.4) and +3.7 (seed 1). A one-root 36.5-bit tree `q1 q2/(eps r^2)`; the 3rd seed recovered it. Not in the pool, K = 1 vs 2-3 for the MAPs. The log form (4 roots, 4 coefficients) is dearer.
- **classic Doppler 5%, seed 2: search, +5.8 nats.** The MAP `exp: inv(c + x3/x2) + ln x1` (30.8 bits) is a cousin of the truth `f0 c/(c - v)` (30.9 bits), lev +4.5 and lpr +1.3 in the truth's favour. Not in the pool (binary-op subtrees on both sides of the division); not one move away (swap of an `exp:` top, a root and its constant).
- **linreg p250 / p250_int, seed 4: likelihood (a spurious input), not search.** The MAP is the 12 true inputs (plus the interaction) and one extra input; the truth scores -1.9 / -2.0 below it: the extra input buys +7.6 nats of evidence and costs 5.7 in prior. The truth is one `informed` delete away from the MAP, is in the pool and was visited by the run. By v2's own posterior this is the correct answer for that data set: a null input among 238 candidates whose evidence gain (7.6 nats) edges out the 5.7-nat price. 4/5 seeds recovered; whether 1/5 is the expected false-positive rate was not measured.

## Summary
Search misses: normal 3/3, G m1 m2 3/3, Coulomb 2/2, Doppler 1/1 (9 of 9 wide/classic misses). In none of them is the truth one move from the MAP, and in none is the truth tree in the pool, so informed/block cannot reach it; `edit` can only reach it through a regrow from the prior (depth <= 3 in the proposal support) from a state that already holds a similar root. Likelihood misses: linreg p250 / p250_int (2/2), where search is fine.
Cause for the wide/classic search misses: the truths need a binary-op subtree on both sides of one operator (`a*b / (c*d^2)`, `(1/r1 - 1/r2) m1 m2`, `f0 c/(c - v)`) or a squared quotient, which the pool lacks (the truth trees are not in `m.tix` in any run; my reading of `grammar` is that level 2 puts at most one binary-op sub-term beside a leaf, not checked beyond membership). A level-3 grammar (or a product/quotient-of-pool-trees move: `mul`/`div` of two pool trees) would put them in the pool.
