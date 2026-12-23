# Overlong equations and early stops of a331ec8 on the 360 new laws (diagnosis, no code changed)
The five frozen files are untouched. Scripts: diag/periodic_diag.py (our fit rerun with the test's settings, then the truth as a state of the same model), diag/overlong_table.py, diag/overlong.py. Rows: results/diag/. The reruns fit the training data as well as the graded equations on 71 of 77 laws (rss within 2%), the other 6 differ by 9-13%.

## (1), (2) The 17 laws with an answer more than 3 times the truth's size: table for 16; 850111 finished later
| law | truth lp (size) | ours (size) | truth - ours | best short seen (size) | nats per added symbol | prior ours / truth | CV gain long v short | evidence gain | CV truth - ours | chi2 ours / short |
|---|---|---|---|---|---|---|---|---|---|---|
| 850207 cos(square(x1)) + 0.5388894027540057*x1 | 375 (6) | 232 (55) | +143 | -328 (3) | 10.8 | -117 / -13 | +58756 | +672 | +10 | 0.90 / 386 |
| 850282 (cos(x1) + sin(square(x1))) + 0.789558815794 | 305 (9) | 156 (55) | +150 | -373 (3) | 10.2 | -114 / -19 | +35425 | +637 | +78 | 1.17 / 236 |
| 850138 exp(cos(square(x1))) + 0.6263277017420079*x1 | 247 (7) | 101 (48) | +147 | -379 (3) | 10.7 | -101 / -16 | +17513 | +576 | +71 | 1.28 / 116 |
| 850243 (sin(square(x1)) - sin(log(x2))) + 0.6301973 | 328 (10) | 196 (52) | +132 | -313 (7) | 11.3 | -111 / -24 | +25043 | +604 | +30 | 1.01 / 163 |
| 850261 (2.19 * sin((x1 * sqrt(x2)))) + 1.2137684421 | 152 (8) | -16 (51) | +168 | -544 (7) | 12.0 | -93 / -20 | +44179 | +607 | +306 | 2.55 / 294 |
| 850025 cos((x3 - sqrt((x1 * x2)))) + 0.519909180276 | 353 (10) | 168 (48) | +185 | -223 (12) | 10.9 | -110 / -28 | +23361 | +475 | +488 | 3.48 / 155 |
| 850007 sin(((x2 + x1) / x3)) + 0.4838566952882577*x | 376 (9) | 196 (61) | +181 | -230 (4) | 7.5 | -152 / -25 | +22928 | +570 | +231 | 1.34 / 153 |
| 850316 (cos((x2 - x1)) * x3) + 1.6777543720283867*x | 12 (9) | -170 (53) | +182 | -445 (7) | 6.0 | -129 / -25 | +10922 | +385 | +391 | 2.49 / 75 |
| 850306 (sqrt((x3 * x1)) * sin((x2 - x1))) + 1.45293 | 82 (12) | -187 (59) | +269 | -286 (12) | 2.1 | -148 / -34 | +4045 | +215 | +665 | 4.72 / 31 |
| 850047 (x3 + exp(sin((x1 + x2)))) + 1.1703736155734 | -30 (10) | -88 (30) | +57 | -322 (10) | 11.7 | -52 / -24 | +1171 | +267 | +24 | 0.96 / 9 |
| 850054 sin((exp(x1) * 0.578)) + 0.5549995800276575* | 378 (8) | -164 (29) | +541 | -249 (9) | 4.3 | -51 / -16 | +17089 | +114 | +22300 | 141.05 / 257 |
| 850327 sin((cos((x2 * sin(x1))) / x2)) + 0.28916965 | 523 (11) | 428 (35) | +95 | 162 (13) | 12.1 | -65 / -31 | +5264 | +301 | +165 | 1.85 / 36 |
| 850121 (x3 * (x1 * sin((x2 + x1)))) + 5.07050128817 | -335 (11) | -505 (53) | +170 | -910 (8) | 9.0 | -116 / -30 | +28827 | +504 | +340 | 2.66 / 191 |
| 850057 (cos(exp((1.47 / x2))) * (x1 + x2)) + 1.5547 | 17 (13) | -110 (41) | +127 | -460 (15) | 13.4 | -84 / -32 | +13747 | +405 | +448 | 2.31 / 80 |
| 850117 (cos(exp(x1)) / square(x1)) + 0.254921626414 | 502 (9) | 449 (27) | +53 | 269 (10) | 10.6 | -51 / -21 | +2827 | +206 | +62 | 1.40 / 20 |
| 850340 ((x2 - x3) / (x1 + (sin(x2) / 2.35))) + 1.43 | 71 (13) | -31 (41) | +102 | -343 (13) | 11.1 | -101 / -34 | +7437 | +377 | +220 | 1.47 / 46 |
16 laws; truth above ours in 16 ; median gap 148.1 ; smallest 52.7 ; median nats per added symbol 10.7

- **Search miss on 16 of 16**, and on the 17th, 850111, too: truth 37, ours -92. The truth beats our answer by 53 to 541 nats (median 148). Neither the truth nor its non-linear term was ever scored, as a root or inside a tree (850282: only the simple term cos(x1)).
- **The prior does charge for length:** 51 to 152 nats for the long answers, 13 to 34 for the truths. The long ones win because every short state seen is far off (chi2 9 to 386).
- **The gain is real.** Each added symbol earns 2 to 13 nats (median 10.7). 5-fold cross-validation with the true noise, which uses neither prior nor evidence formula, prefers the long equation to the short one on 16 of 16, and the truth to the long one on 16 of 16.
- **Laplace term:** every free constant costs a fixed ln(1 + N) / 2 = 2.85 nats, whatever the curvature, so a badly determined constant cannot earn a bonus. Condition numbers are 25 to 5e4 on 15 laws; at most 2 constants per answer are not told from 0.
- **One real fault, 850207:** the stored constants sit next to the rank limit (condition 1.8e5 on recomputation, limit 1e5). A refit from them gives -inf: the state got its score because the optimiser stopped before the degenerate point. The large cancelling numbers of the printed equation come from there. It does not decide the ranking (truth +143).
- **Where they come from:** all of these runs ended at the deadline. On most, one call of the regression move used the whole budget (65-147 s raw) and built the long sum in one go; the chains had little or no time.

## (3) What follows for a remedy
A higher price per symbol would have to rise by about 11 nats per symbol to reverse these cases (today about 2). That would also remove true terms. And it would not find the truth, only report the short state instead: relative squared error on the training inputs .28 on average instead of .019, worse on 16 of 16. So the length is a symptom of the search; as a prior change I do not recommend it.

## All 88 sin / cos misses: the truth's score against ours
| argument inside sin / cos | truth more than 20 nats above | 3 to 20 above | within 3 | more than 3 below | all |
|---|---|---|---|---|---|
| composite | 34 | 7 | 10 | 10 | 61 |
| linear | 5 | 1 | 15 | 6 | 27 |

39 clear search misses, 34 of them with a composite argument. On 41 laws the data do not prefer the truth clearly: a search cannot fix those.

## Gate and time cap (notes/gate_cap.patch, NOT adopted; run together with notes/rank_limit.patch)
Patch: no 3-nat gate, the main search always runs; one call of the regression move gets at most 1/3 of the time left. No estimate of the noise is needed: nothing depends on the residual.
**It does not do its job.** Base = the graded rows, patch = one run each here, host factor 1.259 (errors on own test points; the grader's verdict agrees on 30 of 30 base rows).
```
overlong
850007 sin(((x2 + x1) / x3)) + 0.4838566952882577*x1 | right False False | in 0.0324 0.0422 | ex 1.000 1.000 | secs 113 112 | lp 196 188 | print size 28 29 truth 5 [[10, 1]]
850025 cos((x3 - sqrt((x1 * x2)))) + 0.51990918027602 | right False False | in 0.0092 0.0102 | ex 0.033 0.039 | secs 111 111 | lp 168 151 | print size 29 29 truth 5 [[40, 5]]
850047 (x3 + exp(sin((x1 + x2)))) + 1.170373615573402 | right False True | in 0.0020 0.0002 | ex 0.281 0.000 | secs 111 101 | lp -88 -30 | print size 24 7 truth 5 [[10, 40], [40, 27]]
850054 sin((exp(x1) * 0.578)) + 0.5549995800276575*x1 | right False False | in 0.3634 0.2604 | ex 1.000 0.821 | secs 111 112 | lp -164 -153 | print size 19 20 truth 4 [[40, 25], [40, 1]]
850057 (cos(exp((1.47 / x2))) * (x1 + x2)) + 1.554738 | right False False | in 0.0043 0.0904 | ex 0.016 0.175 | secs 112 113 | lp -110 -428 | print size 25 15 truth 6 [[10, 40]]
850111 (x2 - cos((log(x1) - (x2 - x1)))) + 1.10674924 | right False False | in 0.0066 0.0117 | ex 0.237 0.229 | secs 111 111 | lp -92 -92 | print size 20 20 truth 6 [[10, 12], [40, 16]]
850117 (cos(exp(x1)) / square(x1)) + 0.25492162641497 | right False False | in 0.0004 0.0019 | ex 1.000 1.000 | secs 111 111 | lp 449 352 | print size 16 23 truth 4 [[10, 8]]
850121 (x3 * (x1 * sin((x2 + x1)))) + 5.0705012881700 | right False False | in 0.0030 0.1986 | ex 1.000 0.979 | secs 115 113 | lp -505 -893 | print size 27 6 truth 6 [[10, 1]]
850138 exp(cos(square(x1))) + 0.6263277017420079*x1 | right False False | in 0.0134 0.0145 | ex 1.000 1.000 | secs 113 113 | lp -0 -31 | print size 25 33 truth 3 [[40, 1], [40, 1]]
850207 cos(square(x1)) + 0.5388894027540057*x1 | right False False | in 0.0002 0.0003 | ex 1.000 1.000 | secs 117 118 | lp 232 210 | print size 26 32 truth 3 [[40, 0]]
850243 (sin(square(x1)) - sin(log(x2))) + 0.630197335 | right False False | in 0.0006 0.0006 | ex 1.000 1.000 | secs 112 113 | lp 196 196 | print size 30 30 truth 4 [[40, 1]]
850261 (2.19 * sin((x1 * sqrt(x2)))) + 1.213768442151 | right False False | in 0.0094 0.0078 | ex 1.000 1.000 | secs 111 119 | lp -16 -24 | print size 32 32 truth 5 [[40, 1], [40, 0]]
850282 (cos(x1) + sin(square(x1))) + 0.78955881579418 | right False False | in 0.0012 0.0011 | ex 1.000 1.000 | secs 112 111 | lp 156 113 | print size 34 34 truth 4 [[40, 1], [40, 1]]
850306 (sqrt((x3 * x1)) * sin((x2 - x1))) + 1.4529377 | right False False | in 0.0113 0.0136 | ex 1.000 1.000 | secs 111 114 | lp -187 -187 | print size 32 32 truth 6 [[10, 1]]
850316 (cos((x2 - x1)) * x3) + 1.6777543720283867*x1 | right False False | in 0.0024 0.0041 | ex 0.122 0.119 | secs 112 114 | lp -170 -170 | print size 27 27 truth 5 [[10, 1]]
850327 sin((cos((x2 * sin(x1))) / x2)) + 0.2891696511 | right False False | in 0.0016 0.0013 | ex 0.058 0.061 | secs 111 111 | lp 428 428 | print size 23 23 truth 5 [[10, 26]]
850340 ((x2 - x3) / (x1 + (sin(x2) / 2.35))) + 1.4378 | right False False | in 0.0121 0.0070 | ex 0.163 0.125 | secs 112 112 | lp -31 -53 | print size 24 22 truth 7 [[10, 16]]
mean {'right': (np.float64(0.0), np.float64(0.0588)), 'mse_in': (np.float64(0.0279), np.float64(0.0392)), 'mse_ex': (np.float64(0.6418), np.float64(0.6205)), 'mae_in': (np.float64(0.0784), np.float64(0.1029)), 'mae_ex': (np.float64(0.7295), np.float64(0.708)), 'secs': (np.float64(111.9759), np.float64(112.1353))} print > 3x truth 17 14

shut gate
850065 sin(((exp(x1) * (x2 - x1)) + x2)) + 0.54560840 | right False False | in 0.5195 0.4975 | ex 0.750 0.770 | secs 2 12 | lp -322 -322 | print size 2 2 truth 6 [[10, 10]]
850090 (x2 * cos((x1 * (x2 - (x3 + 2.8))))) + 1.64415 | right False False | in 0.4891 0.5181 | ex 0.930 0.935 | secs 2 14 | lp -664 -664 | print size 2 2 truth 7 [[10, 10]]
850110 sin(((2.48 - x1) - ((x3 - 0.723) * x2))) + 0.5 | right False False | in 0.4344 0.4158 | ex 0.763 0.753 | secs 4 23 | lp -326 -322 | print size 6 6 truth 7 [[10, 40]]
850113 sin(square(((x1 * x2) + x3))) + 0.543502132141 | right False False | in 0.4912 0.4892 | ex 0.748 0.748 | secs 3 16 | lp -327 -327 | print size 2 2 truth 5 [[10, 10]]
850162 cos((((exp(x3) / x3) - x1) * x2)) + 0.54071606 | right False False | in 0.4793 0.4895 | ex 0.785 0.786 | secs 3 19 | lp -328 -328 | print size 2 2 truth 6 [[10, 24]]
850254 cos(((cos((x1 - x2)) * x4) + x3)) + 0.54187549 | right False False | in 0.4993 0.4790 | ex 0.862 0.846 | secs 5 24 | lp -333 -333 | print size 5 5 truth 6 [[10, 10]]
850259 ((x1 - x2) * sin((1.34 * exp(x2)))) + 0.954243 | right False False | in 0.4890 0.5302 | ex 0.608 0.627 | secs 1 12 | lp -510 -510 | print size 2 2 truth 6 [[10, 14]]
850276 cos(((x3 * cos((x2 + x3))) * x1)) + 0.54253752 | right False False | in 0.5104 0.4655 | ex 0.826 0.807 | secs 6 21 | lp -338 -336 | print size 5 8 truth 6 [[10, 39]]
850290 sin(exp(sin((x3 * (x2 * x1))))) + 0.1698154366 | right False False | in 0.5105 0.4975 | ex 0.767 0.784 | secs 4 28 | lp 9 9 | print size 3 3 truth 5 [[10, 10], [40, 13]]
850330 (exp(x1) * sin((x1 * (x2 * x1)))) + 26.6442701 | right False False | in 0.4988 0.5092 | ex 1.000 0.998 | secs 2 11 | lp -1494 -1494 | print size 2 2 truth 6 [[10, 10]]
850334 sin((x1 * square(x1))) + 0.5252498127988271*x1 | right False True | in 0.6277 0.0000 | ex 0.916 0.000 | secs 1 10 | lp -315 405 | print size 3 5 truth 4 [[40, 10]]
mean {'right': (np.float64(0.0), np.float64(0.0909)), 'mse_in': (np.float64(0.5045), np.float64(0.4447)), 'mse_ex': (np.float64(0.814), np.float64(0.7321)), 'mae_in': (np.float64(0.7415), np.float64(0.6567)), 'mae_ex': (np.float64(0.931), np.float64(0.8418)), 'secs': (np.float64(3.1455), np.float64(17.3))} print > 3x truth 0 0
```
- Shut gate: 1 of 11 solved (850334, sin(x1^3)). The main search ran, all chains agreed on the wrong answer and stopped after 10-28 s.
- Unused time: 4 restarts with other seeds on these 11 laws (44 runs) solve one more law, once (850110). More time is not what is missing.
- Overlong: 14 of 17 still overlong, 1 now right. Two of the shorter ones have a much larger error (850057, 850121). The main search often manages one sweep in half the budget.
- PySR has 7 of the 11 and 15 of the 17, so these laws can be found from the data.

**Conclusion: the limit is what the search can propose, not when it stops.** The 17 laws with error above .1 are 97% of our summed error in range; the 11 shut-gate laws are 11 of these 17.

## The stored gate test, split by noise (diag/gate_split.py; a split made after the result)
```
Counter({'nb2': 18, 'normal': 17, 'nb10': 16, 'hetero1': 15, 'gamma5': 14, 'poisson': 12, 't3': 11, 'lognormal': 10, 'hetero|f|': 7})
all                          n 120 | right 45 -> 46 | err 0.2518 -> 0.2702 (+7.3%, 95% [-1.1, +18.1]) | better 5 worse 12 | mse_in 0.1961 -> 0.2131 | mean s 54 -> 68
negative binomial            n  34 | right 1 -> 1 | err 0.6609 -> 0.7395 (+11.9%, 95% [+1.6, +26.2]) | better 3 worse 12 | mse_in 0.5767 -> 0.6367 | mean s 65 -> 98
Poisson                      n  12 | right 7 -> 7 | err 0.0532 -> 0.0148 (-72.2%, 95% [-93.4, +0.0]) | better 1 worse 0 | mse_in 0.0019 -> 0.0019 | mean s 50 -> 53
no negative binomial         n  86 | right 44 -> 45 | err 0.0900 -> 0.0847 (-6.0%, 95% [-20.1, +0.0]) | better 2 worse 0 | mse_in 0.0456 -> 0.0456 | mean s 49 -> 56
no counts at all             n  74 | right 37 -> 38 | err 0.0960 -> 0.0960 (-0.0%, 95% [-0.1, +0.0]) | better 1 worse 0 | mse_in 0.0527 -> 0.0527 | mean s 49 -> 57
no counts, gate shut in base n  26 | right 11 -> 11 | err 0.2077 -> 0.2076 (-0.0%, 95% [-0.0, +0.0]) | better 0 worse 0 | mse_in 0.1324 -> 0.1324 | mean s 13 -> 34
```
All 12 worse draws are negative binomial counts scored as Poisson. Without them dropping the gate changes almost nothing: 2 better, 0 worse of 86, 7 s more on average.

## The rank limit (diag/rank_limit.py, 41 stored fits of 27 laws)
673 of 13,903 scored states with free constants (4.8%) lose their score when refitted from their own constants; 34 of these are within 20 nats of the best state; 1 of 35 best states (850207). 536 of the 673 (80%) have a condition number of 1e4 to 1e5, just below the limit; notes/rank_limit.patch finishes the optimisation there before a state counts, so it can cover those 80%. Harm and time not tested yet.

## Frequency scan for sin / cos of a non-linear argument (notes/waves.patch): one attempt, time-boxed. NOT adopted: two of the marks missed
Proposal only; prior and score unchanged. For the residual of the current equation: periodogram of f sin(w z + c), amplitudes in closed form, the 12 best scored exactly, then clean; repeated while the score rises, before the regression move.
z = every one-argument node of the grammar (without neg, sin, cos) on an input, products, ratios. With at most 6 inputs also two features in one argument, free frequencies. f = 1 or a library feature or its inverse (more than 6 inputs: 1 or an input). Fixed before any run on the 28 laws; one limit for many inputs (f) was added after a look at time only.

| mark, fixed before the run | result | |
|---|---|---|
| at least 10 of the 28 laws right | 13 (before: 0) | met |
| error in range on them at least halved | .215 -> .161 (-25%); extrapolation .709 -> .313 | MISSED |
| no loss on the 60 harm laws | right 38 -> 39, error .0071 -> .0071 (60 pairs) | met |
| median time up by at most 20% | 76.2 -> 95.2 s on the laws (+25%); linreg 3.7 -> 6.3 s | MISSED |

- The error does not halve because 8 laws stay at about .5: three or more terms, or something nested, inside the argument. They carry nearly all of what is left.
- One law got much worse: 850057, .004 -> .391. The scan alone had reached a far better state (lp -297) than the final answer (lp -639). Cause not looked into.
- Overlong answers on the 17 laws: 17 -> 3.
```
overlong
850007 sin(((x2 + x1) / x3)) + 0.4838566952882577*x1 | right False True | in 0.0324 0.0000 | ex 1.000 0.000 | secs 113 70 | lp 196 370 | print size 28 7 truth 5 [[10, 12]]
850025 cos((x3 - sqrt((x1 * x2)))) + 0.51990918027602 | right False True | in 0.0092 0.0000 | ex 0.033 0.000 | secs 111 111 | lp 168 353 | print size 29 6 truth 5 [[40, 40]]
850047 (x3 + exp(sin((x1 + x2)))) + 1.170373615573402 | right False False | in 0.0020 0.0004 | ex 0.281 0.001 | secs 111 110 | lp -88 -45 | print size 24 13 truth 5 [[10, 0], [40, 0]]
850054 sin((exp(x1) * 0.578)) + 0.5549995800276575*x1 | right False True | in 0.3634 0.0000 | ex 1.000 0.000 | secs 111 110 | lp -164 378 | print size 19 5 truth 4 [[40, 40], [40, 40]]
850057 (cos(exp((1.47 / x2))) * (x1 + x2)) + 1.554738 | right False False | in 0.0043 0.3913 | ex 0.016 1.000 | secs 112 112 | lp -110 -639 | print size 25 5 truth 6 [[10, 0]]
850111 (x2 - cos((log(x1) - (x2 - x1)))) + 1.10674924 | right False True | in 0.0066 0.0002 | ex 0.237 0.001 | secs 111 111 | lp -92 37 | print size 20 8 truth 6 [[10, 40], [40, 26]]
850117 (cos(exp(x1)) / square(x1)) + 0.25492162641497 | right False True | in 0.0004 0.0000 | ex 1.000 0.000 | secs 111 111 | lp 449 502 | print size 16 6 truth 4 [[10, 28]]
850121 (x3 * (x1 * sin((x2 + x1)))) + 5.0705012881700 | right False True | in 0.0030 0.0000 | ex 1.000 0.000 | secs 115 112 | lp -505 -335 | print size 27 7 truth 6 [[10, 40]]
850138 exp(cos(square(x1))) + 0.6263277017420079*x1 | right False False | in 0.0134 0.0002 | ex 1.000 0.001 | secs 113 111 | lp -0 221 | print size 25 14 truth 3 [[40, 0], [40, 0]]
850207 cos(square(x1)) + 0.5388894027540057*x1 | right False True | in 0.0002 0.0000 | ex 1.000 0.000 | secs 117 110 | lp 232 375 | print size 26 5 truth 3 [[40, 10]]
850243 (sin(square(x1)) - sin(log(x2))) + 0.630197335 | right False False | in 0.0006 0.0001 | ex 1.000 0.010 | secs 112 111 | lp 196 326 | print size 30 9 truth 4 [[40, 0]]
850261 (2.19 * sin((x1 * sqrt(x2)))) + 1.213768442151 | right False False | in 0.0094 0.0009 | ex 1.000 1.000 | secs 111 112 | lp -16 59 | print size 32 23 truth 5 [[40, 0], [40, 0]]
850282 (cos(x1) + sin(square(x1))) + 0.78955881579418 | right False True | in 0.0012 0.0000 | ex 1.000 0.000 | secs 112 111 | lp 156 305 | print size 34 7 truth 4 [[40, 0], [40, 0]]
850306 (sqrt((x3 * x1)) * sin((x2 - x1))) + 1.4529377 | right False True | in 0.0113 0.0000 | ex 1.000 0.000 | secs 111 79 | lp -187 82 | print size 32 7 truth 6 [[10, 12]]
850316 (cos((x2 - x1)) * x3) + 1.6777543720283867*x1 | right False True | in 0.0024 0.0000 | ex 0.122 0.000 | secs 112 96 | lp -170 12 | print size 27 6 truth 5 [[10, 10]]
850327 sin((cos((x2 * sin(x1))) / x2)) + 0.2891696511 | right False False | in 0.0016 0.0013 | ex 0.058 0.061 | secs 111 111 | lp 428 428 | print size 23 23 truth 5 [[10, 1]]
850340 ((x2 - x3) / (x1 + (sin(x2) / 2.35))) + 1.4378 | right False False | in 0.0121 0.0002 | ex 0.163 0.000 | secs 112 111 | lp -31 38 | print size 24 13 truth 7 [[10, 18]]
mean {'right': (np.float64(0.0), np.float64(0.5882)), 'mse_in': (np.float64(0.0279), np.float64(0.0232)), 'mse_ex': (np.float64(0.6418), np.float64(0.122)), 'mae_in': (np.float64(0.0784), np.float64(0.0379)), 'mae_ex': (np.float64(0.7295), np.float64(0.1476)), 'secs': (np.float64(111.9759), np.float64(105.8353))} print > 3x truth 17 3

shut gate
850065 sin(((exp(x1) * (x2 - x1)) + x2)) + 0.54560840 | right False False | in 0.5195 0.4975 | ex 0.750 0.770 | secs 2 1 | lp -322 -322 | print size 2 2 truth 6 [[10, 0]]
850090 (x2 * cos((x1 * (x2 - (x3 + 2.8))))) + 1.64415 | right False False | in 0.4891 0.5181 | ex 0.930 0.935 | secs 2 2 | lp -664 -664 | print size 2 2 truth 7 [[10, 0]]
850110 sin(((2.48 - x1) - ((x3 - 0.723) * x2))) + 0.5 | right False True | in 0.4344 0.0000 | ex 0.763 0.000 | secs 4 28 | lp -326 316 | print size 6 9 truth 7 [[10, 10]]
850113 sin(square(((x1 * x2) + x3))) + 0.543502132141 | right False False | in 0.4912 0.4892 | ex 0.748 0.748 | secs 3 2 | lp -327 -327 | print size 2 2 truth 5 [[10, 0]]
850162 cos((((exp(x3) / x3) - x1) * x2)) + 0.54071606 | right False False | in 0.4793 0.4895 | ex 0.785 0.786 | secs 3 2 | lp -328 -328 | print size 2 2 truth 6 [[10, 0]]
850254 cos(((cos((x1 - x2)) * x4) + x3)) + 0.54187549 | right False False | in 0.4993 0.4790 | ex 0.862 0.846 | secs 5 4 | lp -333 -333 | print size 5 5 truth 6 [[10, 0]]
850259 ((x1 - x2) * sin((1.34 * exp(x2)))) + 0.954243 | right False True | in 0.4890 0.0000 | ex 0.608 0.002 | secs 1 16 | lp -510 165 | print size 2 10 truth 6 [[10, 34]]
850276 cos(((x3 * cos((x2 + x3))) * x1)) + 0.54253752 | right False False | in 0.5104 0.4655 | ex 0.826 0.807 | secs 6 20 | lp -338 -332 | print size 5 6 truth 6 [[10, 10]]
850290 sin(exp(sin((x3 * (x2 * x1))))) + 0.1698154366 | right False False | in 0.5105 0.4975 | ex 0.767 0.784 | secs 4 5 | lp 9 9 | print size 3 3 truth 5 [[10, 0], [40, 0]]
850330 (exp(x1) * sin((x1 * (x2 * x1)))) + 26.6442701 | right False False | in 0.4988 0.6699 | ex 1.000 1.000 | secs 2 14 | lp -1494 -1483 | print size 2 10 truth 6 [[10, 15]]
850334 sin((x1 * square(x1))) + 0.5252498127988271*x1 | right False True | in 0.6277 0.0000 | ex 0.916 0.000 | secs 1 8 | lp -315 405 | print size 3 5 truth 4 [[40, 10]]
mean {'right': (np.float64(0.0), np.float64(0.2727)), 'mse_in': (np.float64(0.5045), np.float64(0.3733)), 'mse_ex': (np.float64(0.814), np.float64(0.607)), 'mae_in': (np.float64(0.7415), np.float64(0.5367)), 'mae_ex': (np.float64(0.931), np.float64(0.6907)), 'secs': (np.float64(3.1455), np.float64(9.2545))} print > 3x truth 0 0
```
Harm:
```
60 laws: 60 pairs | right 38 -> 39 | mse_in 0.0071 -> 0.0071 | mse_ex 0.1250 -> 0.1109 | mae_in 0.0209 -> 0.0206 | mae_ex 0.1709 -> 0.1568 | median s 76.2 -> 95.2, mean 73.0 -> 83.2 | same answer 54
   850077 right False True in 0.00059 0.00004 ex 0.088 0.000 lp 9.3 31.2 secs 111 111 | cos(add(add(c*cos(c*x1), x3), x4)) + x1 + x2 | sin(add(add(x3, x4), sqrt(x1))) + x1 + x2
   850325 right False False in 0.00013 0.00007 ex 1.000 0.243 lp -515.2 -516.2 secs 107 110 | exp: cube(x2) + ln(x1) + sq(exp(x2)) + x2 | mul(mul(cos(c*(c + x2)), x2), x1) + x1
20 linreg N = 50: 20 pairs | right 12 -> 12 | mse_in 0.2686 -> 0.2686 | median s 3.7 -> 6.3, mean 7.6 -> 12.5 | same answer 20
```
Not run: the 30 family sets asked for later, fresh draws. No new seeds touched.

## Rank fix alone (notes/rank_limit.patch): harmless, but no gain and slower
```
60 laws: 60 pairs | right 38 -> 38 | mse_in 0.0071 -> 0.0071 | mse_ex 0.1250 -> 0.1251 | mae_in 0.0209 -> 0.0210 | mae_ex 0.1709 -> 0.1685 | median s 76.2 -> 99.8, mean 73.0 -> 84.1 | same answer 56
   850077 right False False in 0.00059 0.00048 ex 0.088 0.004 lp 9.3 -42.5 secs 111 111 | cos(add(add(c*cos(c*x1), x3), x4)) + x1 + x2 | cos((c + add(add(x3, x4), sqrt(x1)))) + div(x4, x1) + x1 + x
   850356 right False False in 0.00058 0.00085 ex 0.500 0.588 lp 350.8 348.9 secs 29 49 | exp: eml(c*x1, x1) | exp: ln(x1) + sq(x1)
20 linreg N = 50: 20 pairs | right 12 -> 12 | mse_in 0.2686 -> 0.2686 | median s 3.7 -> 4.0, mean 7.6 -> 8.4 | same answer 20
```

## Round 2 (ordered after round 1 had missed its marks; only the fresh draws 870,000-870,119 count)
Candidate = a331ec8 + notes/round2.patch (infer.py 4aa82c5c2ae03f62, model.py afae3c7d00f2d774). It holds:
1. The accepted speed commits (branch speed, c7b6973; there bit-identical on 107 of 107 runs).
2. **Best finite state kept (a fault of the default):** `go` kept only the 30 best states of the regression move. On 850057 all 30 have a pole inside the data range (predictions up to 15,000 where y goes to 13); the best state without one was number 303 (lp -283) and was lost, the run answered x1 + x2 (-639). Now the best state proven finite is always kept. In 41 stored fits of the default the best scored state is not finite in 3, by more than 20 nats in 2 (850005, 850138).
3. The finiteness proof uses 2,000 cells also after the deadline (then it stops at the first proven state); affordable since the speed commits. This was NOT the cause of 850057, as first reported.
4. The frequency scan (waves, pursue), now in place of the first pilot instead of beside it, on at most 300 rows, with a clock check (without them: 18 s for one scan with 5 inputs and 1,000 rows, 17 s over the deadline).

Development runs (before the change of rows and clock check, which leaves N = 300 as it is): 28 laws 13 right (0 before), error in range on the 17 overlong ones .028 -> .006; 60 harm laws right 38 -> 39, error .0071 -> .0071, median time 76 -> 70 s; 20 linreg sets N = 50 same answers, 3.7 -> 5.0 s; 30 family sets same answers, no false symbolic term, 9.9 -> 12.6 s. 810005 is not found: `pick` drops x224 before the scan (mild-symbolic has a patch for that).
Checks: sanity 80/80 with the same equations, kernelcheck, mixcheck, peelcheck pass; 18 deadline runs at most 2.1 s over.
Driver: diag/fresh_drive.py.

### Verdict on the 120 fresh laws (graded by the auditor, grid-audit 404b9ea): NOT ADOPTED
2afce91 against a331ec8, same host, law by law:

| mark | result | |
|---|---|---|
| right answers, 80% interval above 3 points | 69 -> 75 of 120: +3.9 points [+1.5, +6.6] | missed |
| squared error in range, 80% interval above .01 | .0271 -> .0135: gain .011 [.005, .020] | missed |
| overlong equations at most a third | 9 -> 2 | passed |
| median time at most +10% | 64.0 -> 63.8 s | passed |

Both intervals lie above 0 but not above the amount asked for: probably an improvement, not one of proven useful size. 95 of 120 equations are identical; the gain in error rests on 4 laws (870,016, 870,008, 870,062, 870,108). Right answers: 7 gained, 1 lost (870,040). The candidate holds four changes (speed, best finite state kept, full proof depth, scan), so the effect belongs to the bundle. These 120 laws are open now and decide nothing more.

### How often does a331ec8 lose its best finite state? (diag/finite_loss.py, results/diag/finite_loss.jsonl)
All states a fit had scored, against the reported one.

| sets | best state has a pole | a better finite state was scored but not reported | mean error, reported -> best finite |
|---|---|---|---|
| 28 real | 1 | 1 (ctr23_kin8nm: +87 nats, error .648 -> .482) | .399 -> .393 |
| 100 family (810,000-099) | 0 | 0 | .181 -> .181 |

So the fault is rare on this kind of data (1 of 128) but large when it strikes; it needs a fit that ends at the deadline or finds many states with poles.

## Combined candidate (WORK IN PROGRESS, not frozen, no fresh data): notes/combined.patch on a331ec8
Round 2 (2afce91) + cheapest_tree.patch of branch synthesis (a class of equal functions is represented by its cheapest tree) + two pieces of waste removed from the scan. `EML_OFF=scan,keep,cheap` switches parts off, for the attribution only. infer.py cab4aa5ecc41b9ca, model.py afae3c7d00f2d774.
Arms in the rows: A = a331ec8, R = 2afce91, C = combined, D = C without cheap, E = without scan, G = without keep. combined_dev.jsonl and combined_switches.jsonl were run BEFORE the waste was removed, combined_final.jsonl after it.

| data | right | same answer | time (median) |
|---|---|---|---|
| 88 known laws, R -> C | 52 -> 54 (850151, 850256 gained, none lost) | 80 | 95.0 -> 98.6 s |
| 20 linreg sets N = 50, R -> C | 12 -> 12 | 20 | 8.9 -> 8.8 s |
| 100 family sets, A -> C (waste removed) | false symbolic terms 2 -> 2, error in range .1818 -> .1814 | 97 | 7.2 -> 9.3 s, typical set +17% (+.9 s), sum +3% |

- **The scan costs time on mostly linear data and changes nothing there:** 49 family sets, median 12.0 s with all parts, 5.5 s without the scan, 11.7 s without keep, a331ec8 8.6 s; all answers equal. No gate for it (decision of the coordinator: a hidden sine is worth more than seconds).
- **Waste removed, answers unchanged (100 of 100 family sets):** the second peel of a fit repeated the same scan (now kept in m.waved); each pair of features was computed twice and half of it masked. Typical set +30% -> +17%.
- cheap adds .6 - 2.1 s per fit, only with up to 4 inputs. One family answer (810053) scores 2.2 nats lower with it, same error.

## Pair start for the regression: tested by count, DROPPED (diag/pair_count.py, results/diag/pair_count.jsonl)
Occasion: y = x1 x2 x3 (1/x5 - 1/x4) (N = 1,800, noise .1), missed because one lucky column, ln(x4/x5), beats either half of the right pair. The best pair as a start finds it in the first pilot (-2618 against -2712).
Count on the 360 known laws, first pilots, all pairs of columns: the best pair beats the regression by 3 nats or more in 7,789 of 452,710 solves (1.7%). Of 139 laws answered wrongly it gives the right equation in 3 where the pilots do not, and beats the reported equation in 1 (850050, by 3 nats). Of 221 answered rightly it is earlier in 4. Cost: as much as the regressions themselves, +48% on the pilots.
The kind it would help: a product times a difference of two inverses (gravity law); hardly present in the 360.

### Checks of the combined candidate (infer.py cab4aa5ecc41b9ca)
kernelcheck, peelcheck pass; mixcheck passes, largest share difference .004 (.047 before cheapest_tree: one of 8 chains never reached the two best states); sanity 80/80 with the same equations and scores; 18 deadline runs at most 2.6 s over, no wrong prior. Waste removal: same answers on 100 of 100 family sets, 20 of 20 linreg sets, 82 of 88 laws; the other 6 are runs cut off by the deadline (right: 2afce91 52, before the removal 54, after it 55). Those law runs were not paired in time, so they say nothing about seconds.

## Airfoil with 4 times the budget (diag/real_late.py, results/diag/airfoil_late.txt; development set ctr23_airfoil_self_noise, folds of real_cv.py)
| fold | a331ec8: error | combined: error | combined without the scan |
|---|---|---|---|
| f0 | .116 | .103 | .116 |
| f1 | .117 | .117 | .117 |
| f2 | .101 | .087 | not run |
| f3 | .181 | .098 | .147 |
| f4 | .134 | .091 | .134 |
| mean | .130 | .099 | |

- **The loss** (cause found by the session real-data, 2b59b367; confirmed here): in the normal fit of a331ec8 on f0, f3, f4 none of the 60 best states is proven finite; the first provable one is number 141, 501, 515 and was thrown away, so the answer falls to stage 1 (lp about -3480 instead of -3007, -3019, -3005). The lognormal fit saved the answer on this host.
- **keep alone (scan off) repairs that:** normal fits report the best provable state (-3007, -2985, -3005). It keeps the 30 best states plus the ONE best that passes, not the 30 best that pass; for the answer that is the same, the later chains get fewer good starts.
- **It does not repair the proof:** these answers lie 90 - 130 nats below the best scored state. With the scan the search takes another way, and in all 10 fits 58 - 60 of the best 60 states pass, the best one always.
- **Time:** 98% goes into the first call of the regression move (4 climbs per noise model), about 1 s into the shallow chains. The full chains never start, with 1x or 4x: sweeps [40, 0].

### Why the proof fails (diag/proof_cap.py, diag/mean_value.py, results/diag/airfoil_proof.txt)
Denominators like 1.88/x5 + x1 - 1.86 sqrt(x1/x5), nearly a complete square: smallest value 67, but the interval rules take the three terms as independent. Fits without the scan, the 60 best states:

| fit | 2,000 cells (now) | 20,000 cells | 200,000 cells | mean-value form, 200,000 cells |
|---|---|---|---|---|
| f3 lognormal | 4, first number 33 | 52, first number 1 | 60 | 60 |
| f4 lognormal | 12, first number 29 | 60, first number 1 | 60 | 60 |
| f0 normal | 0 | 0 | 0 | 0 |
| f3 normal | 0 | 0 | 0 | 60, first number 1 |
| f4 normal | 0 | 0 | 0 | 37, first number 4 |

- 20,000 cells cost about .01 s per state (one number changed); the mean-value form .15 - 1.2 s per state at 200,000 cells, about 45 lines.
- **Random points are no substitute for the proof:** on f4 the best three states have a true pole at a corner of the box (denominator down to -2.7), and 200,000 random points missed it. The mean-value form refuses them correctly.
- The prototype holds on 120,597 random cells over all 9,354 trees of the grammar. It is NOT in the candidate.

### Why a331ec8 gives other airfoil answers on runner-3: the amount of search
Repeats on one host; raw seconds, errors on the test fold. runner-3 had about 875 raw seconds, between the last two columns.

| fold, version | x2 (330 s) | x4 (437 s) | x8 (1,310 s) |
|---|---|---|---|
| f0 a331ec8 | .116 | .116 | **.347** (stage 1) |
| f3 a331ec8 | .181 | .181 | **.284** (-3435, best scored -2832) |
| f0 combined | .103 | .103 | .085 |
| f3 combined | .098 | .098 | .099 |

- More search finds more states with a better score whose finiteness is not proven; at x8 they push every provable state out of the 30 kept in the lognormal fit as well. Not chance: more time makes the old version worse.
- Combined: no answer fell back in these 6 runs. At x8 the best 60 states of the normal fit of f3 are not proven (first provable: number 345); keep caught it (-2861), and the lognormal fit won.
- So "the best state always passes" holds up to x4 only.

### Would 20,000 cells help the combined candidate? Count on the 28 real sets, 1x (results/diag/finite_loss_combined.jsonl)
45 fits: the best scored state passes at 2,000 cells in all of them. Nothing to gain at the normal budget. The 1x count says nothing about longer runs.

## Last test of the combined candidate be9cfad8 on 240 new laws (auditor, grid-audit notes/sine_test.md): NOT PASSED by the written marks
Right 137 -> 155 (18 gained, none lost), squared error .0230 -> .0114, median time 74.3 -> 66.5 s, no harm on 200 mostly linear sets. Overlong equations 11 -> 4, at most 3 were allowed. Adoption as an exception is the owner's decision. These laws are not to be used for tuning this step, and it is not tested again.
