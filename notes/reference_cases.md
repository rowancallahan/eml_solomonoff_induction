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
5. **Error in the reference, found by a second program (evidence.py):** exp(c x) had probability 0, because the largest c of the grid gave exp(700), whose square overflows. Repaired by scaling each column; `reference.py test` now compares with a direct sum. Cases 1-5 hold no free constants and stay. **Cases 6-8 computed again: no best equation changed, no share of a best equation moved by more than .006.** Calibration set b ran with the repaired code. Then every equation with probability exactly 0 was counted (zeros.py): none in cases 1 to 5; one in each of 6, 7, 8, eml(x, x) + exp(x) + ln(x), rightly, since eml(x, x) = exp(x) - ln(x).

## Results
Fast = today's package; exact = the enumerated posterior. m: probability of the equations never scored; e: largest error of today's score among scored equations with share above 1e-4, and its spread among the equations that hold 95% of the stated probability (only the spread matters, theory.md).
| case | exact best | fast best | same | stated | exact share of that one | m | e, nats | spread, nats | "surely the best" | equations | scored |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 weak | no term | no term | yes | .84 | .84 | .005 | 3.55 | .00 | yes | 12,883 | 25 |
| 2 present | x1 + x2 | x1 + x2 | yes | .76 | .75 | .024 | .03 | .01 | yes | 12,883 | 21 |
| 3 exp output | exp: x2^2 + x1 | exp: x1 + x2 | **no** | .55 | .41 | .070 | 2.65 | .42 | no | 12,883 | 18 |
| 4 ten inputs | exp: e^x2 + x1 | the same | yes | .65 | .97 | .000 | 49.3 | 2.99 | no | 50,851 | 124 |
| 5 linear | x1 + x2 | x1 + x2 | yes | .63 | .61 | .031 | .00 | .00 | yes | 121,576 | 36 |
| 6 saturation | ln x | ln x | yes | .74 | .74 | .031 | 1.92 | 2.26 | no | 26,820 | 82 |
| 7 frequency | sin(c x) | sin(c x) | yes | .87 | **.39** | .148 | 2.71 | 2.71 | no | 26,820 | 102 |
| 8 rate | exp: x | exp: x | yes | .97 | .94 | .033 | .81 | .00 | yes | 26,820 | 25 |

- Same best equation in 7 of 8. Linear terms: stated and exact share agree to .02. The gaps (3, 4, 7) come from the prior on exp output and on free constants, not from the search and hardly from Laplace (theory.md).
- The best equation is not always the truth: in cases 2, 4, 5 and 6 the exact posterior itself prefers another one (too few rows, or a truth outside the cheap forms: 2 x / (1.5 + x) has an exact share near .001). No better computation repairs that.

## Calibration (calibration.py): truths drawn from the prior
| | exact, stated / right | fast, stated / right | rank uniform (KS p) | marks |
|---|---|---|---|---|
| a, 300 data sets, space of case 1 | .623 / .633 | .640 / .633 | .84 | met |
| b, 100 data sets, space of case 6 | .759 / .720 | .778 / .720 | .56 | met (b fast: .058 off, inside 2.6 errors = .107, not inside .05) |

Fast and exact named the same best equation in all 400. The fast answer never scored the truth in 3% (a) and 4% (b).
**Limits, not foreseen when the marks were set:** the prior draws a free constant in only 1 of the 100 truths of b, so b says nothing about constants. Of the truths of a, 58 have an exp output, and the best equation was right in none of them: with the level drawn from 0 to 200 sigma the curve is mostly invisible under the noise, and the linear form wins. So the calibration checks linear terms and the bookkeeping, not the two places where fast and exact differ. A test of those needs truths drawn given "has a constant" and given "exp output visible"; not done.
Not done either: the reference sampler on the enumerated spaces and beyond (total variation at most .03).

## Second calibration, given a class (calibration2.py): marks fixed before the run
Truths from the prior restricted to a class; shares computed inside the same class. c: 200 sets, a free constant. d: 100 sets, exp output made visible by its level m, uniform on (0, 2 sigma); by design, before any draw, the curvature is then at least about a quarter of the noise. The class is known here and not to a user, so this tests the evidence formula, not a user's shares.
Marks, exact shares: rank uniform KS p > .01; stated minus right within .05 or 2.6 errors; grid change of the leaders at most .05 nats. Today's score on the whole class, and the fast answer's equations of the class, are held against the same .05 or 2.6 errors as a finding: failing it is a result about the formula, not an error of the test.
**Changes before a valid run.** (1) c: one free constant now on 60,000 grid points; with 3,000 cos(c x) was off by up to .5 nats. (2) d: a first run of 65 sets is thrown away. The reference missed the sharp peak of the true equation in 4 sets (truths at m near 0 rise above e^30, rounding ate the residuals). Now: residuals computed directly, least-squares fit as second start, and m uniform on (.1, 2) sigma instead of (0, 2). The prior has the same limits, so the statement stays valid. New seeds 7_350_000 + i. Same marks.

**Result** (results/true_sampler/calibration2.txt). Stated share of the best equation inside the class, and how often it was the truth:
| shares | c, free constant (200): stated / right | d, visible exp output (100): stated / right |
|---|---|---|
| exact | .278 / .295, rank KS p .57 | .940 / .930, rank KS p .60 |
| today's score on every equation of the class | **.354 / .175**, rank KS p < .001 | .951 / .920, rank KS p .44 |
| the fast answer's own equations of the class | **.662 / .144** | **.981 / .920** |

- Exact shares: marks on calibration met in both. **The mark on the grid (.05 nats) FAILED in 5 of 200 sets of c** (.11, .11, .14, .22, .89), met in d (.02). Without those 5: .275 / .292, KS p .44, the same picture.
- **c: today's formula is too sure, about twice, and names another best equation than the exact posterior in 144 of 200 sets;** it is right in 17.5%, the exact one in 29.5%. It treats every constant alike, whatever its size; the reference expects sizes near the range of x. Two limits: the truths were drawn from the reference's own prior, which must favour the reference; and on the 560 open sets the same prior did not give more right answers (test b, 0 won, 1 lost).
- d: today's formula holds up, with the same best equation in 98 of 100. It is an easy test: 91 of 100 truths are plain exp(x), the cheapest equation of the class.
- The last row is no share a user sees: the package was not told the class. Its best equation lay in the class in 2% (c) and 40% (d) of the sets; otherwise it preferred an equation outside, mostly a cheaper one that these noisy data do not contradict. In c it had scored 30% of the exact probability of the class.
