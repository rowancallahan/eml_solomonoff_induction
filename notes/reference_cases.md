# Reference (part B): case list, before anything is run
Space of a case: every equation with at most K terms from the list "terms", linear or exp output, one tree per class a + b t, finite on the box. All enumerated, every integral with a stated error (aim: .01 nats). Target: today's model with the two additions of notes/theory.md (exp output, free constants). Beside it the same space with today's scores, to separate the change of the target from the error of the evidence.

| case | inputs, rows | truth | terms | K |
|---|---|---|---|---|
| 1 weak | 2, 30 | 3 + .3 x1, sd .9 | trees up to 3 symbols | 2 |
| 2 present | 2, 30 | 3 + .6 x1 x2, sd .6 | the same | 2 |
| 3 exp output | 2, 30 | exp(.2 + .5 x1 - .4 x2^2), sd .1 | the same | 2 |
| 4 ten inputs | 10, 60 | exp(x1 - x2^2), sd 5% | inputs, u(x), products, ratios | 2 |
| 5 linear | 10, 100 | x1 - x2 + .5 x3, sd 1 | inputs, u(x) | 3 |
| 6 saturation | 1, 40 | 2 x / (1.5 + x), sd .05 | up to 3 symbols, and one free constant | 2 |
| 7 frequency | 1, 40 | sin(2.3 x), sd .2 | the same | 2 |
| 8 rate | 1, 40 | exp(-.8 x), sd .05 | the same | 2 |

Cases 1-3 are those of verify_small.py (12,884 graphs), cases 4 those of the failed runs. For each: e = largest and 95% error of today's evidence among equations with share above 1e-4; missing mass m of a normal fit; same best equation or not; stated against true share of the best; whether the certificate "surely the best" holds.
Calibration: 300 truths drawn from the prior on the space of case 1, and 100 on case 6: rank of the truth uniform (KS p > .01); stated share of the best against its hit rate within .05 or 2.6 errors.
Reference sampler on the enumerated spaces: total variation at most .03, 8 chains; then on cases 1-3 without the limit on symbols (up to 40 bits), where two-sided bounds (theory.md, Guarantees 5) are the check for linear output.
