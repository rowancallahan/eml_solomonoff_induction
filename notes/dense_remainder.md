# A sparse equation plus a dense normal remainder (idea on paper, nothing built)

**Model.** y = a + sum_k b_k root_k(x) + Z u + e, with Z the standardised inputs, u ~ N(0, (t2 / p) I), e ~ N(0, s2 I). Summed over u this is the present model with another noise covariance:

  y ~ N(a + F b, s2 V),  V = I + h Z Z' / p,  h = t2 / s2.

One new number, h. h = 0 is today's model; no roots and h > 0 is the dense hypothesis of `dense_check.py`. So one model covers sparse, dense and both. The equation stays the sparse part; the remainder is reported beside it as "many small linear effects, share of variance ...".

**Is it closed-form?** For additive graphs with normal noise, yes, given h. With one eigen-decomposition Z Z' / p = Q diag(d) Q' (once per data set), multiply y, the constant and every column of F by W = diag((1 + h d)^-1/2) Q'. Then the noise is s2 I again and the g-prior, a, b and s2 integrate out as now. Two changes to the score: the term -1/2 sum_i log(1 + h d_i), and the constant is no longer orthogonal to the roots after whitening, so it has to be projected out explicitly instead of by centring. The g-prior is then (F' V^-1 F)^-1 s2 g, i.e. unit information under the correlated noise: that is the natural reading, not a new choice.
- **Free constants inside roots:** the same least squares on whitened residuals, then Laplace as now.
- **Exp output with normal noise:** the same, if the remainder is added after the exp. **Lognormal noise:** remainder on the log scale, same algebra. **Poisson:** not closed-form; leave the remainder out there.
- **h:** a grid of about 6 values, as in class Linear, averaged with equal weights, plus h = 0 with prior mass 1/2. No tuning. That mass is a prior choice and has to be argued: 1/2 says "a dense part is as likely as none".

**Cost.** Once per data set: the eigen-decomposition, N^3 (N = 1,200: about a second) and Q'F for the candidate columns.
Per state: whitening a new column costs N^2 if it is not in the pool (1.4 million operations at N = 1,200, against N K^2 for the fit, some thousands), after that N per value of h. So a linear state costs about 7 times today's, one fit for each h. A state with inner constants re-evaluates its columns at every step of the least squares and pays N^2 each time: that is where it could become much slower.
Cheaper: search at one h (the best for the current state, updated between sweeps) and average over h only for the states that are reported. That keeps the search near today's speed for linear states. It changes proposals only, not the target, if the final scores use the full average.

**What could go wrong.**
1. *It can swallow weak terms.* A true term with a small coefficient is explained by u for free, while as a root it pays its bits. Expect fewer weak linear terms in the equation, not only on dense data. Nonlinear terms are safer: Z u contains none.
2. *With N < p, Z u can fit nearly anything*; then h and s2 are only told apart by the spectrum d. The evidence handles that, but expect flat posteriors of h.
3. *Predictions need u:* E[u | y] = (h / p) Z' V^-1 (y - a - F b). So a prediction uses all p inputs, and "the equation's prediction" and "the model's prediction" differ. Both must be reported.
4. *A new noise model for every score:* all fast scores (working response, centring, Gram matrices) must move to whitened columns. It touches the frozen files in many places; it is a new version, not a switch.

**Against the simple choice between graph and dense** (`dense_check.py`): that needs no change to the search and one extra score. The remainder is worth it only if data with both a few large terms and many small ones are common; the auditor's dense block (cells X and S) and the wide real sets can show that before anything is built: compare a graph fitted to y with one fitted to the residual of the dense fit.

# Tried after the search (`dense_mix.py`): one evidence over graph x h

y = graph + a + e, cov(e) = s2 (I + h K), K = Zs Zs'. h: 0 and the 6 values of class Linear, 1/7 each, times the graph's prior. States: the 10 best stored graphs (family) or only the reported one (dense block, real sets: no others were stored) and the empty graph. Prediction: average over the states. No new search. One variant.
Approximations: constants inside roots stay at the stored fit; exp output and lognormal noise are linearised there; the empty graph has normal noise only, as today's dense state. At h = 0 the stored scores come back exactly on the family and the dense block. On real sets they differ on 7 sets where the stored constants belong to the refit without intercept or were polished (naval 193 nats, energy 4, tecator 1.1, others < .2).
`graphs`: the same average with h = 0 only. `graphs_or_dense`: h = 0 for graphs, every h for the empty graph. `joint`: everything; `joint_one`: only the best graph and the empty one. w_*: mean posterior weight of a graph with h = 0, a graph with h > 0, the dense state, the constant.

## family
| part | sets | equation | dense | more | both | graphs | graphs_or_dense | joint | joint_one | w_h0 | w_both | w_dense | w_const | off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.177 | 0.422 | 0.159 | 0.149 | 0.167 | 0.160 | 0.151 | 0.150 | 0.211 | 0.572 | 0.211 | 0.007 | 0.000 |
| L | 100 | 0.170 | 0.336 | 0.150 | 0.134 | 0.155 | 0.144 | 0.134 | 0.138 | 0.196 | 0.534 | 0.267 | 0.004 | 0.000 |
| M | 90 | 0.201 | 0.475 | 0.182 | 0.175 | 0.194 | 0.190 | 0.181 | 0.174 | 0.207 | 0.610 | 0.172 | 0.011 | 0.000 |
| N | 10 | 0.037 | 0.800 | 0.037 | 0.055 | 0.046 | 0.046 | 0.049 | 0.049 | 0.400 | 0.600 | 0.000 | 0.000 | 0.000 |

| gain of joint over | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|
| equation | +0.027 | +0.009 to +0.042 | +0.016 to +0.037 | 0.97 | ahead by the amount |
| more | +0.009 | -0.006 to +0.017 | +0.001 to +0.014 | 0.42 | ahead, amount open |
| both | -0.001 | -0.016 to +0.005 | -0.009 to +0.003 | 0.00 | equal |
| graphs_or_dense | +0.009 | +0.005 to +0.015 | +0.006 to +0.013 | 0.34 | ahead, amount open |

largest |stored score - score at h = 0|: [(0.0, 810199), (0.0, 810198), (0.0, 810197), (0.0, 810196), (0.0, 810195), (0.0, 810194), (0.0, 810193), (0.0, 810192)]

## block
| part | sets | equation | dense | more | both | graphs | graphs_or_dense | joint | joint_one | w_h0 | w_both | w_dense | w_const | off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 100 | 0.597 | 0.406 | 0.386 | 0.350 | 0.595 | 0.381 | 0.340 | 0.340 | 0.005 | 0.302 | 0.674 | 0.019 | 0.000 |
| D | 40 | 0.732 | 0.378 | 0.378 | 0.398 | 0.732 | 0.379 | 0.379 | 0.379 | 0.000 | 0.000 | 0.988 | 0.012 | 0.000 |
| S | 30 | 0.564 | 0.502 | 0.465 | 0.366 | 0.563 | 0.457 | 0.366 | 0.366 | 0.011 | 0.573 | 0.388 | 0.028 | 0.000 |
| X | 30 | 0.450 | 0.348 | 0.317 | 0.269 | 0.445 | 0.307 | 0.262 | 0.262 | 0.006 | 0.434 | 0.542 | 0.019 | 0.000 |

| gain of joint over | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|
| equation | +0.256 | +0.216 to +0.303 | +0.229 to +0.286 | 1.00 | ahead by the amount |
| more | +0.046 | +0.031 to +0.064 | +0.036 to +0.057 | 1.00 | ahead by the amount |
| both | +0.009 | +0.003 to +0.018 | +0.005 to +0.014 | 0.41 | ahead, amount open |
| graphs_or_dense | +0.040 | +0.027 to +0.057 | +0.031 to +0.051 | 1.00 | ahead by the amount |

largest |stored score - score at h = 0|: [(0.0, 840099), (0.0, 840098), (0.0, 840097), (0.0, 840096), (0.0, 840095), (0.0, 840094), (0.0, 840093), (0.0, 840092)]

## real
| part | sets | equation | dense | more | both | graphs | graphs_or_dense | joint | joint_one | w_h0 | w_both | w_dense | w_const | lognormal | off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 36 | 0.383 | 0.469 | 0.357 | 0.356 | 0.383 | 0.353 | 0.351 | 0.351 | 0.288 | 0.341 | 0.343 | 0.028 | 0.267 | 5.501 |
| dense | 14 | 0.275 | 0.398 | 0.265 | 0.271 | 0.275 | 0.276 | 0.275 | 0.275 | 0.389 | 0.296 | 0.315 | 0.000 | 0.187 | 13.774 |
| nls | 2 | 0.962 | 0.990 | 0.973 | 0.956 | 0.962 | 0.973 | 0.970 | 0.970 | 0.252 | 0.199 | 0.118 | 0.431 | 0.000 | 0.008 |
| sparse | 7 | 0.206 | 0.432 | 0.209 | 0.206 | 0.207 | 0.208 | 0.208 | 0.208 | 0.327 | 0.567 | 0.106 | 0.000 | 0.373 | 0.567 |
| unclear | 5 | 0.504 | 0.686 | 0.515 | 0.497 | 0.504 | 0.514 | 0.512 | 0.512 | 0.424 | 0.346 | 0.229 | 0.000 | 0.285 | 0.024 |
| wide, dense | 5 | 0.560 | 0.373 | 0.373 | 0.452 | 0.557 | 0.373 | 0.369 | 0.369 | 0.000 | 0.185 | 0.815 | 0.000 | 0.238 | 0.000 |
| wide, unclear | 3 | 0.416 | 0.341 | 0.430 | 0.308 | 0.416 | 0.335 | 0.333 | 0.333 | 0.005 | 0.372 | 0.580 | 0.043 | 0.588 | 0.362 |

| gain of joint over | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|
| equation | +0.030 | +0.010 to +0.062 | +0.016 to +0.050 | 0.97 | ahead by the amount |
| more | +0.004 | -0.009 to +0.027 | -0.003 to +0.017 | 0.24 | open |
| both | +0.004 | -0.005 to +0.019 | -0.003 to +0.013 | 0.18 | open |
| graphs_or_dense | +0.002 | +0.001 to +0.003 | +0.001 to +0.003 | 0.00 | ahead, amount open |

largest |stored score - score at h = 0|: [(np.float64(192.505), 'ctr23_naval_propulsion_plant'), (np.float64(3.956), 'ctr23_energy_efficiency'), (np.float64(1.085), 'tecator'), (np.float64(0.166), 'ctr23_california_housing'), (np.float64(0.13), 'ctr23_concrete_compressive_strength'), (np.float64(0.12), 'ctr23_white_wine'), (np.float64(0.032), 'ctr23_space_ga'), (np.float64(0.016), 'ctr23_forest_fires')]

**Reading.** On the dense block joint beats "more evidence" by .046, all of it in X and S. On the sparse family (+.009) and the real sets (+.004) the minimum amount is not reached. It does fall back to the empty graph on wide dense data: .369 against .560 for the equation and .373 for more evidence (QSAR-10811 is the exception, weight on equation + h, and there it is better: .405 against .425).
Averaging has one cost: on ESL one fold has an equation with an infinite prediction; its weight of about 1e-4 makes the whole average infinite (.291 against .140).
By the rule set before the run, the simple version stays. The fresh seeds 810,500-810,599 were not drawn.
