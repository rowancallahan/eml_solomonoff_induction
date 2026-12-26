# 50 opened laws with constants (laws_targeted.json, seeds 850000-850359): marks before the run
Fits: today's version once per law (rules_run.py, 120 s). Then the stored equations are ranked again, one rule changed at a time: (1) Cauchy(0, 5) and (0, 25) on free constants, (2) nest = 2, 4 (today 0), (3) prior on g.
Marks (coordinator): right won - lost >= +3 "better", >= 0 "no harm". Beside it the squared error on new points. Truths apart by the number of inner operators (at most 1; 2 or more), counted as `nest` counts them.
"Right" = the FORM refitted to the noiseless law fits everywhere within 1e-4 (as in our classic benchmark), not the auditor's judge, whose code needs files that are not here. The 50 laws were chosen because they have a constant inside a term: no statement about laws in general.

# Result (results/true_sampler/laws.txt; every changed answer listed there)
| rule changed | right of 50 | changed answers | won : lost | verdict | mean error (today .0203) |
|---|---|---|---|---|---|
| today | 19 | - | - | | |
| Cauchy(0, 5) on constants | 16 | 13 | **0 : 3** | **harm** | .0193 |
| Cauchy(0, 25) | 14 | 17 | **0 : 5** | **harm** | .0193 |
| nest = 2 | 19 | 6 | 0 : 0 | no harm | .0193 |
| nest = 4 | 19 | 8 | 0 : 0 | no harm | .0192 |
| prior on g | 20 | 15 | 2 : 1 | no harm | .0201 |

No change reaches "better" (+3). The differences of the mean error (.001) are about one standard error and come from 2 or 3 laws that every arm has wrong.

Truths with at most 1 inner operator (14): today 8 right; Cauchy 0 : 1, nest 0 : 0, prior on g 0 : 0. With 2 or more (36): today 11 right; Cauchy 0 : 2 and 0 : 4, **nest 0 : 0**, prior on g 2 : 1.

- **Constants:** with the test b on the open sets (0 : 1 and 1 : 2) the Cauchy prior lost 11 and won 1 right answers over both scales. Typical: x3 / (c + x1) becomes x3 / sqrt(x1). Case 7 and the second calibration showed that today's STATED share of such equations is too high; they do not show that the answer is wrong. **Keep today's price, keep the warning in the output.** For 187 and 199 equations the integral stayed too inexact and today's score was kept.
- **Nesting:** the price up to 4 bits did not remove a right nested answer here. But every answer is ranked among equations found WITHOUT the price; a search under it could find fewer nested ones. Over 560 open sets and these laws: nest = 4 won 2, lost 0.
- **Prior on g:** 9 : 9 over both.
- **What limits us here is the search, not the ranking:** of the 31 wrong answers the right form was among the 60 best scored equations in 6, in 25 it was not (never scored, or far down). No change of prices can repair those 25.
- Some wrong answers are nearly right ones, e.g. sqrt(x) for sqrt(x - .4), with errors of 1e-4: at 5% noise the data do not separate them.
