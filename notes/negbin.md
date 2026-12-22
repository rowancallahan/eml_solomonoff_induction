# A dispersion for counts (experiment, off by default)

`notes/patches/negbin.patch` on f258d6a (branch synthesis) plus the deadline fix: noise "negbin", Var = mu + alpha mu^2, alpha >= 0 the ML value per graph
(mean and alpha are orthogonal: two alternations of LM and a 1-d search). Every graph has one alpha, so its prior cancels: no code-length switch, no tuned constant
(the search runs over 1e-6 .. 1e3 and alpha = 0). Screens use the alpha of the best graph so far. noise = "poisson" scores are unchanged (checked to 1e-4).
Lines: model.py +33 -8, infer.py +4 -4 (and the deadline line), bench_unified.py +1 -1.
Both generators of `sim_rand` are this family (nb2: alpha = .5, nb10: .1), so one alpha covers them.

## Scores only, the 46 count draws of the gate test (`nb_score.py`)
| draws (with an encodable truth) | likelihood | truth above both arms' answers | error of the higher-scored answer |
|---|---|---|---|
| negative binomial, 34 (30) | Poisson | 0 | .7335 |
| negative binomial, 34 (30) | negbin | 27 | .6583 |
| true Poisson, 12 (11) | Poisson | 0 (truth ties the answer in 6) | .0124 |
| true Poisson, 12 (11) | negbin | 0 (truth ties the answer in 6) | .0124 |

## Paired fits (`nb_ab.py`, `results/nb_ab_report.txt`; marks committed before them)
| cases | n | right Poisson / negbin | MSE (in, ex mean; capped) | MSE in | MSE ex | MAE in | MAE ex | median s |
|---|---|---|---|---|---|---|---|---|
| poisson suite | 48 | 24 / 22 | .1612 / .1800 | .0840 / .0899 | .2384 / .2700 | .2109 / .2228 | .3367 / .3644 | 4.0 / 5.1 |
| fresh draws, negative binomial | 28 | 0 / 5 | .6761 / .2659 | .5850 / .2086 | .7672 / .3232 | .6394 / .3466 | .8017 / .4441 | 32.7 / 8.2 |
| fresh draws, Poisson | 12 | 7 / 7 | .0143 / .0144 | .0051 / .0051 | .0236 / .0236 | .0388 / .0390 | .0616 / .0615 | 14.1 / 16.9 |

**Marks:** suite right down by at most 1: **FAIL** (-2). Negative binomial draws error at least 10% lower: **PASS** (-61%). No run without an answer.

**The two losses** (both true Poisson data):
- exp2, N = 100, seed 1: the model. negbin prefers `x1` with alpha = .23 over the truth `x1 + x2` (alpha = .13) by 1.3 nats: the free dispersion takes up a missing term.
- hill2, N = 1000, seed 0: the search. The truth's lp is .6 nats above the answer.

A possible repair for the first, not tried: count alpha = 0 (Poisson) and alpha > 0 as two models, the second paying 1/2 ln N (2.3 nats at N = 100). That is the extra code switch that was to be avoided, so it is the owner's call.
