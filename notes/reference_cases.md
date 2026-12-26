# Reference (part B): case list, before anything is run
Space of a case: every equation with at most K terms from the list "terms", linear or exp output, one tree per class a + b t, finite on the box. All enumerated, every integral with a stated error (aim: .01 nats). Target: today's model with the two additions of notes/theory.md (exp output, free constants). Beside it the same space with today's scores, to separate the change of the target from the error of the evidence.

| case | inputs, rows | data seed | truth | terms | K |
|---|---|---|---|---|---|
| 1 weak | 2, 30 | 1 | 3 + .3 x1, sd .9 | trees up to 3 symbols | 2 |
| 2 present | 2, 30 | 1 | 3 + .6 x1 x2, sd .6 | the same | 2 |
| 3 exp output | 2, 30 | 1 | exp(.2 + .5 x1 - .4 x2^2), sd .1 | the same | 2 |
| 4 ten inputs | 10, 60 | 104 | exp(x1 - x2^2), sd 5% of the signal's | inputs, u(x), products, ratios | 2 |
| 5 linear | 10, 100 | 105 | x1 - x2 + .5 x3, sd 1 | inputs, u(x) | 3 |
| 6 saturation | 1, 40 | 106 | 2 x / (1.5 + x), sd .05 | up to 3 symbols, and u(c x) or u(x + c) | 2 |
| 7 frequency | 1, 40 | 107 | sin(2.3 x), sd .2 | the same | 2 |
| 8 rate | 1, 40 | 108 | exp(-.8 x), sd .05 | the same | 2 |

Fixed in reference.py (CASES) and here, pushed before the first run. Inputs uniform: cases 1-3 as in verify_small.py, the others on (.5, 3). **Cases 1-3 were seen before** (verify_small.py and both failed samplers); 4-8 are new draws. Free constants: exp, sin, cos of c x; ln, 1/x, root, square, cube, sin of x + c; linear output only when an equation has one; fractions as constants are not in the space.
Units: the Cauchy scale 5 is measured in 1 / range(x) for c x and in mean |x| for x + c, so metres or millimetres give the same (asserted in `reference.py test`). Cases 6-8 also at scales 1 and 25.
Main table, for the UNCHANGED model (g = N): missing mass m, evidence error e, same best equation, stated share, true share, certificate or not. A fast answer outside the space is counted apart. The prior on g only beside it.

Cases 1-3 are those of verify_small.py (12,884 graphs), case 4 is like the law with 10 inputs on which tempered SMC failed. For each: e = largest and 95% error of today's evidence among equations with share above 1e-4; missing mass m of a normal fit; same best equation or not; stated against true share of the best; whether the certificate "surely the best" holds.
Calibration: 300 truths drawn from the prior on the space of case 1, and 100 on case 6: rank of the truth uniform (KS p > .01); stated share of the best against its hit rate within .05 or 2.6 errors.
Reference sampler on the enumerated spaces: total variation at most .03, 8 chains; then on cases 1-3 without the limit on symbols (up to 40 bits), where two-sided bounds (theory.md, Guarantees 5) are the check for linear output.

## Changes after the first results (all stated here)
1. sin(x + c) integrated over one period: precision only.
2. At the coordinator's request, cases 6-8 also hold all three-term equations without free constants, linear output. In case 7 this lowered the true share of the best equation from .73 to .39: such sums compete with the sine.
3. Equal forms are one equation: "exp output without a term" is the constant; a minus sign that a free constant absorbs; cos(x + c) = sin(x + c').
4. The exp output is in the space when more than half of y is positive, as in the package. The first version asked for all y > 0 and so left it out in cases 4 and 7, by mistake; case 4 then said "best equation not found" although the space lacked it. Both computed again. Case 5 stays at linear output (three-term exp equations are too many).
5. **Error in the reference, found by a second program (evidence.py):** exp(c x) had probability 0, because the largest c of the grid gave exp(700), whose square overflows. Repaired by scaling each column; `reference.py test` now compares with a direct sum. Cases 1-5 hold no free constants and stay. **Cases 6-8 and the split of case 7 in theory.md are computed again; their numbers above and in results/ are provisional until then.** Calibration set b starts with the repaired code.
