# Where we lose to lasso on real data (development, exploratory)
117 open measured sets, 5 folds, stored predictions (ours a331ec8 on 98 sets, final-v3-fix on the 19 former TEST sets). Not loadable here: yacht, auto_mpg, nutrimouse, bristle3, tpod. Error as in the TEST: relative to the training mean, cap 1 per set; 95% intervals. No sealed data; the cut at 50 inputs was chosen by the auditor after seeing 9 of these 25 wide sets. `real_loss.py`, `real_linear_only.py`, rows in results/real_loss.

**Over all sets there is no gap (-.006 [-.043, +.028]); we lose only with more than 50 inputs (25 sets: .613 v .505) and are ahead of lasso below (92 sets: .536 v .574).**

## 1. The gap in steps (they add up; the order is a choice)
| step | all 117 | p > 50 (25) | p <= 50 (92) |
|---|---|---|---|
| gap, ours - lasso | -.006 [-.043, +.028] | **+.104 [+.052, +.196]** | -.037 [-.078, -.004] |
| runaway predictions: ours cut to the range of the training y | +.025 [+.012, +.048] | **+.053 [+.015, +.143]** | +.016 [+.007, +.034] |
| our terms and curves -> least squares on the same inputs | -.067 [-.101, -.042] | -.023 [-.066, -.001] | -.079 [-.119, -.048] |
| shrinkage on the same inputs | .000 [-.001, +.002] | -.001 [-.007, +.001] | +.001 [-.001, +.002] |
| inputs we leave out | +.035 [+.026, +.047] | **+.076 [+.050, +.111]** | +.024 [+.016, +.035] |

- Negative = our curves help. They do, in both groups.
- Lasso gains from the same cut too (.021 at p > 50). With both cut the wide gap is +.071 [+.036, +.118].
- **Runaway:** 13 of 585 folds predict more than 10 sd from the mean; putting lasso there closes .035 of the .104. Not mainly exp output (.026) or rows outside the box of our inputs (.005 [-.010, +.036]).
- **Coefficients of the chosen linear terms are not the problem**: shrinking them changes nothing.

## 2. Averaging
- predict-avg tested no set with more than 32 inputs. On its 28 real sets: mean +.007 worse, median -.002, both open. So it says nothing about wide sets.
- Within linear equations (below) the posterior average beats the best equation: +.024 [+.009, +.063]. Averaging over our own curved equations on wide sets is untested: only the best state is stored.

## 3. Linear-only option on the 25 wide sets (class Linear, unchanged; at most 48 s a fit)
| prediction | error | it - lasso | share of the gap closed |
|---|---|---|---|
| ours | .613 | +.104 [+.052, +.195] | |
| ours, cut to the y range | .554 | +.050 [-.006, +.101] | 55% |
| ours or the "many small effects" line, by evidence (as now) | .589 | +.078 [+.023, +.184] | 22% |
| best linear equation | .533 | +.027 [+.007, +.061] | 74% |
| every input, small coefficients, on y | .514 | +.007 [-.011, +.040] | 91% |
| **posterior average over the linear equations** | **.506** | **+.002 [-.009, +.012]** | **98%** |

- Why the present line closes only 22% where every input on y closes 91%: nearly all of the difference is three sets. ames_housing (.853 v .206, one fold) and Allstate (.737 v .544): lognormal noise, the line is fitted to ln y and its exponential runs away. NIR (1.000 v .170): the evidence keeps the equation, which runs away in one fold.
- Linear-only reaches lasso, it does not pass it, and loses our curves (tecator .046 v .013). For p <= 50 it would cost our lead.

## What follows (proposals, nothing changed)
1. The average over linear equations as a second prediction beside the equation on wide sets, or one posterior over both classes. No new method. It is not one readable equation.
2. A check of the reported equation for runaway predictions; the hard cut above is a diagnosis, not a derived rule.
3. The "many small effects" line on y also when the equation has lognormal noise.
All of this was found on these sets; only a new sealed test can confirm it.
