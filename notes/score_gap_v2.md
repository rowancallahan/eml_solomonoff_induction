# Score gap on the v2 misses (branch graph-ablation)

`score_gap_v2.py` (v2 code from origin/graph-v2 at 11f35fc, unedited) -> `results/score_gap_v2.jsonl`, one row per miss (45 = every `recovered: false` row of results/v2_classic.jsonl for the nine equations; the generating-noise (normal) run).
For each run the true graph is built by hand and scored with v2's own `Model.state` (exact log evidence `lev` + log prior `lpr` = `lp`; free constants from v2's grid start and from the true values, then `polish`; best kept).
d = truth - MAP, so **d > 0 is a search miss** (the target prefers the truth), **d < 0 is a prior/likelihood miss** (the target prefers the MAP). Split: prior miss if lev(truth) >= lev(MAP), likelihood miss if lev(truth) < lev(MAP). "tie" = same graph (|d| < .05).

**Two MAPs.** The recorded rows do not reproduce under 11f35fc: re-running the same seed with the same code gives a different MAP in 19 of 45 runs (26 reproduce exactly; the file looks like it predates the last code edits). So the gap is given against both the recorded MAP (lp, bits, K from the row; lev/lpr recomputed from them) and the MAP of a fresh run (which also gives the move-reachability and "visited" columns).

## Expressibility
All nine truths are expressible in v2's node set. Forms that carry one constant too many are rank deficient and score -inf (`b` rescales them): e.g. `b inv(c + a exp(d t))`, `b x0 (c + a q)^-1/2`, Haldane as `b x/(c + a x^2 + d x)`. The scored forms fix the redundant constant (1 as a rational, or the leading coefficient 1 of the denominator):
Hill n=2 `inv(c + x^2)`; Hill n=3 `inv(c + x^3)`; Monod `inv(c + x)` (each also scored as `x^k/(c + x^k)`); Haldane `x/(x + c + a x^2)` and `inv(c + inv x + a x)`; logistic `inv(1 + exp(d + a t))`;
relativistic `x1 inv(sqrt(1 + a (v/c)^2))` (also all-rational `1 - (v/c)^2`); Planck `x^3/eml(x/T, eml(1,1))` (pure EML, `exp - 1` = eml(., e)) and `x^3/(c + exp(x/T))`; competitive `x/(x + c + a I)`; Bateman two roots `exp(a t), exp(b t)` and one root `exp - exp`.

## Table
| equation | misses | truth bits | MAP bits (recorded) | median d_lp (lev / lpr) vs recorded | search / prior / lik / tie (recorded) | median d_lp vs rerun | search / prior / lik / tie (rerun) |
|---|---|---|---|---|---|---|---|
| Hill n=2 | 5 | 19.3 | 19.3 | +3.1 (+3.8 / -0.7) | 5 / 0 / 0 / 0 | +0.0 | 0 / 0 / 0 / 5 |
| Hill n=3 | 6 | 17.8 | 17.8 | +1.0 (+3.1 / -1.4) | 4 / 1 / 0 / 1 | +0.0 | 0 / 1 / 0 / 5 |
| Monod | 2 | 11.8 | 11.8 | +2.8 (+2.4 / +0.3) | 2 / 0 / 0 / 0 | +0.0 | 0 / 0 / 0 / 2 |
| Haldane | 6 | 27.6 | 16.5 | -6.0 (+0.3 / -6.3) | 0 / 3 / 3 / 0 | -6.0 | 0 / 3 / 3 / 0 |
| logistic | 2 | 26.6 | 17.0 | -6.0 (+0.0 / -6.0) | 0 / 1 / 1 / 0 | -5.9 | 0 / 1 / 1 / 0 |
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
- **Haldane (6), logistic (2), Bateman (6): prior/likelihood misses, small gap.** d = -2 to -9 nats. Truth bits 27.6 / 26.6 / 26.1 vs MAP bits 16-19. lev is within about +-3 of the MAP: 1% noise has lev +1 to +3 for the truth (prior misses), 5% noise lev -2 to 0 (likelihood misses: a cheap 2-3 term smooth model is as good a fit). Haldane's truth was visited in all six reruns, so search is not the problem there.

## Single-move reachability from the MAP
Computed from the support of each proposal (informed/block need pool trees; indep/screen need pool or prior-support trees; edit via `qedit`, wrap via insert/remove of one unary/sc/sh node) against the fresh MAP with every constant freed. In 12 runs the fresh MAP already is the truth (Hill, Monod: trivially "reachable"). Of the other 33 runs the truth is **never** one move away from the MAP: it always differs in K and in the tree (competitive, Planck, relativistic, Haldane, logistic, Bateman, plus Hill n=3 at 5% seed 0), so no single proposal connects the MAP to the truth. Reaching it takes at least two moves, one of which goes through a worse state when truth < MAP anyway.

## Reading
- **Search misses (truth > MAP):** competitive (6/6), Planck (5/6), and the stale Hill/Monod rows. Fixable by pool/DMAX depth (competitive) and a Planck-aware node (eml(., e) for exp - 1).
- **Prior/likelihood misses (truth < MAP):** Haldane, logistic, Bateman, relativistic. Searching harder will not help; the target prefers a 16-19-bit multi-root surrogate over a 26-50-bit exact formula by 2-9 nats. For logistic and Haldane the truth costs ~10 more bits than the surrogate, each constant in a constant-bearing node is also charged 1/2 log N in lev.
- Planck and competitive would be recovered by search alone; relativistic, Haldane, logistic and Bateman would not even with perfect search.

Caveats: 45 runs, constants of the truth fitted by LM from two starts (a poor local optimum would understate the truth); a form with another constant parametrisation could score slightly higher; the reproducibility problem above affects the "recorded" columns only.
