# Overlong equations and early stops of a331ec8 on the 360 new laws (diagnosis, no code changed)
The five frozen files are untouched. Scripts: diag/periodic_diag.py (our fit rerun with the test's settings, then the truth as a state of the same model), diag/overlong_table.py, diag/overlong.py. Rows: results/diag/. The reruns fit the training data as well as the graded equations on 71 of 77 laws (rss within 2%), the other 6 differ by 9-13%.

## (1), (2) The 17 laws with an answer more than 3 times the truth's size: 16 done, 850111 still running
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

- **Search miss on 16 of 16.** The truth beats our answer by 53 to 541 nats (median 148). Neither the truth nor its non-linear term was ever scored, as a root or inside a tree (850282: only the simple term cos(x1)).
- **The prior does charge for length:** 51 to 152 nats for the long answers, 13 to 34 for the truths. The long ones win because every short state seen is far off (chi2 9 to 386).
- **The gain is real.** Each added symbol earns 2 to 13 nats (median 10.7). 5-fold cross-validation with the true noise, which uses neither prior nor evidence formula, prefers the long equation to the short one on 16 of 16, and the truth to the long one on 16 of 16.
- **Laplace term:** every free constant costs a fixed ln(1 + N) / 2 = 2.85 nats, whatever the curvature, so a badly determined constant cannot earn a bonus. Condition numbers are 25 to 5e4 on 15 laws; at most 2 constants per answer are not told from 0.
- **One real fault, 850207:** the stored constants sit next to the rank limit (condition 1.8e5 on recomputation, limit 1e5). A refit from them gives -inf: the state got its score because the optimiser stopped before the degenerate point. The large cancelling numbers of the printed equation come from there. It does not decide the ranking (truth +143).
- **Where they come from:** all of these runs ended at the deadline. On most, one call of the regression move used the whole budget (65-147 s raw) and built the long sum in one go; the chains had little or no time.

## (3) What follows for a remedy
A higher price per symbol would have to rise by about 11 nats per symbol to reverse these cases (today about 2). That would also remove true terms. And it would not find the truth, only report the short state instead: relative squared error on the training inputs .28 on average instead of .019, worse on 16 of 16. So the length is a symptom of the search; as a prior change I do not recommend it.

## Early stops (60 of the 88 sin / cos misses done, those that ended first)
The gate (more than 3 nats gained by the regression move with a non-linear term) stayed shut on 11, all with a composite argument: there the truth is always far above our answer. On the other 49 most misses are near-ties.
