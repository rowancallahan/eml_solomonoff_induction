# The new version once on the 103 measured development sets: plan, before any fit

**What runs.** 103 sets x 5 folds = 515 fits, `real_next.py`. Code: a331ec8 + notes/main_next.patch of synthesis (combined candidate, w = 1/2; commit and hash follow once its check has passed) + patches/dense4.patch, which changes neither search nor equation (check_dense4.py). One fit gives the equation, "many small effects" and the odds between them. Rows, folds, budget (120 reference seconds, .92 of it ours) as before; 3 fits side by side instead of 4, for memory; a fit that is not ok stops the run. The hash of the five code files is in every row. Nothing of the sealed half (data/real_split.json) is loaded. One run, no variants.

**Against stored rows** (results/real_runs.csv): old equation (a331ec8), old with "more evidence", Operon (operon_mdl), PySR (pysr_pick), TabPFN, boosting, ridge, lasso, spike and slab (boom_all).

**Compared**, each set one unit, error over all held-out rows / that of the training mean (squared) or median (absolute), capped at 1; 80% and 95% intervals from audit/posterior.py, amount .01:
1. Main: gain of the new equation over the old equation, squared error, 103 sets. "No harm" needs a 95% lower end above -.01; "gain" needs the 95% interval above 0. Else: open.
2. The new equation, without and with the line, over every other method. With the line = the prediction of whichever has the higher evidence.
3. The same in absolute error.
4. Means by cell (wide or not x sparse, dense, unclear, nls). Three cells have 4 to 7 sets: described, no claim.
5. Length (tokens, median): new, old, Operon, PySR.
6. The five largest losses and gains by name.

**Limits, known now.** Old and new fits come from different hosts and times, so the difference contains rerun noise, not measured here. These sets have been looked at many times: this is a check for harm, not proof of a lead. Real sets have no known truth, so nothing here says whether the terms are right.

**Report checked:** the old fits given in as new ones: difference 0, and the intervals published before come out again (ridge -.009 to +.066, Operon -.040 to +.023, TabPFN -.147 to -.089).

**Time:** about 6 h on one host; earlier budgets were often not used up on small sets.

**Start, 24 December 00:33 UTC.** Code: a331ec8 + main_next.patch (synthesis 2795a7fc, blob a3a784c7) + patches/dense5.patch, hashes in patches/dense5.sha256. The auditor found 29 of 30 and 20 of 20 equations the same as in the version tested before; synthesis' longer check still runs. If it changes an answer, these rows are thrown away unread. Nothing is graded before all 515 rows exist. Four parts, each with its own host factor.

# Result, 24 December: 515 of 515 fits, graded once

- **Main comparison: gain.** New equation over old, squared error: +.016 (95% +.008 to +.027), .548 -> .531. The rule set before asked for a lower end above 0. Absolute error: +.009 (+.004 to +.016).
- **TabPFN stays clearly ahead:** by .099 (.074 to .129) of the equation, by .082 (.053 to .115) with the line.
- **Operon, squared error: open** (equation +.011, -.024 to +.042; with the line +.027, -.005 to +.062). PySR: equation +.024 (-.001 to +.049), with the line +.041 (+.007 to +.078). Absolute error: ahead of both. Boosting, squared: open, with and without the line.
- Ridge, lasso, spike and slab: ahead of all three, now also with the equation alone (+.042, +.038, +.053, all 95% intervals above 0). The old equation was open against ridge.
- **The line** wins in 210 of 515 folds. With it instead of the equation: +.017 (95% -.005 to +.041), the 95% interval holds 0. Most of it comes from the 7 wide dense sets (.550 -> .370); it is slightly worse on sparse sets (.336 -> .340) and on nls (.859 -> .872).
- Length: 25 tokens, was 22. Operon 26, PySR 15. The gain is partly paid with longer equations.
- Largest losses: 18ProductivityPrediction -.108, CSM -.070, colleges_usnews -.059.

**Limits.** 21 comparisons per error measure, not corrected; one is the main one. The sets have been looked at many times, so a gain here is not proof on fresh sets. Rerun noise between hosts is not in the intervals. While the last 13 or so fits ran, a patch check used one of the 4 cores beside them; that can only have cost the new version search time. "Verdict" below is that of audit/posterior.py and uses the 80% interval; the text above uses 95%.

103 sets; the line leads in 210 of 515 folds

### squared error

| method | all (103) | wide, sparse (4) | wide, dense (7) | wide, unclear (4) | not wide, sparse (22) | not wide, dense (20) | not wide, unclear (29) | not wide, nls (17) |
|---|---|---|---|---|---|---|---|---|
| equation | 0.531 | 0.554 | 0.550 | 0.366 | 0.336 | 0.449 | 0.558 | 0.859 |
| with the line | 0.514 | 0.555 | 0.370 | 0.292 | 0.340 | 0.449 | 0.540 | 0.872 |
| old equation | 0.548 | 0.550 | 0.600 | 0.376 | 0.345 | 0.462 | 0.580 | 0.872 |
| old, with the line | 0.527 | 0.553 | 0.390 | 0.401 | 0.345 | 0.437 | 0.567 | 0.878 |
| Operon | 0.542 | 0.592 | 0.692 | 0.371 | 0.351 | 0.455 | 0.539 | 0.861 |
| PySR | 0.556 | 0.620 | 0.720 | 0.419 | 0.366 | 0.473 | 0.537 | 0.878 |
| TabPFN | 0.431 | 0.447 | 0.437 | 0.240 | 0.283 | 0.386 | 0.396 | 0.775 |
| boosting | 0.516 | 0.561 | 0.459 | 0.527 | 0.391 | 0.456 | 0.486 | 0.810 |
| ridge | 0.574 | 0.567 | 0.378 | 0.323 | 0.462 | 0.474 | 0.564 | 0.995 |
| lasso | 0.570 | 0.499 | 0.393 | 0.365 | 0.455 | 0.477 | 0.561 | 0.985 |
| spike and slab | 0.585 | 0.508 | 0.463 | 0.353 | 0.459 | 0.494 | 0.577 | 0.996 |

| new | gain over | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|
| equation | with the line | -0.017 | -0.041 to +0.005 | -0.031 to -0.004 | 0.01 | BEHIND |
| equation | old equation | +0.016 | +0.008 to +0.027 | +0.010 to +0.023 | 0.91 | ahead by the amount |
| equation | old, with the line | -0.004 | -0.020 to +0.010 | -0.014 to +0.005 | 0.03 | open |
| equation | Operon | +0.011 | -0.024 to +0.042 | -0.011 to +0.031 | 0.52 | open |
| equation | PySR | +0.024 | -0.001 to +0.049 | +0.009 to +0.040 | 0.88 | ahead, amount open |
| equation | TabPFN | -0.099 | -0.129 to -0.074 | -0.118 to -0.082 | 0.00 | BEHIND |
| equation | boosting | -0.015 | -0.047 to +0.019 | -0.035 to +0.006 | 0.07 | open |
| equation | ridge | +0.042 | +0.010 to +0.081 | +0.020 to +0.066 | 0.97 | ahead by the amount |
| equation | lasso | +0.038 | +0.007 to +0.077 | +0.017 to +0.063 | 0.96 | ahead by the amount |
| equation | spike and slab | +0.053 | +0.023 to +0.091 | +0.033 to +0.077 | 1.00 | ahead by the amount |
| with the line | old equation | +0.033 | +0.013 to +0.060 | +0.020 to +0.049 | 0.99 | ahead by the amount |
| with the line | old, with the line | +0.012 | -0.004 to +0.036 | +0.002 to +0.026 | 0.58 | ahead, amount open |
| with the line | Operon | +0.027 | -0.005 to +0.062 | +0.007 to +0.049 | 0.86 | ahead, amount open |
| with the line | PySR | +0.041 | +0.007 to +0.078 | +0.019 to +0.064 | 0.96 | ahead by the amount |
| with the line | TabPFN | -0.082 | -0.115 to -0.053 | -0.103 to -0.063 | 0.00 | BEHIND |
| with the line | boosting | +0.002 | -0.038 to +0.043 | -0.023 to +0.028 | 0.35 | open |
| with the line | ridge | +0.059 | +0.025 to +0.099 | +0.037 to +0.084 | 1.00 | ahead by the amount |
| with the line | lasso | +0.056 | +0.021 to +0.096 | +0.033 to +0.081 | 0.99 | ahead by the amount |
| with the line | spike and slab | +0.071 | +0.036 to +0.112 | +0.048 to +0.096 | 1.00 | ahead by the amount |

### absolute error

| method | all (103) | wide, sparse (4) | wide, dense (7) | wide, unclear (4) | not wide, sparse (22) | not wide, dense (20) | not wide, unclear (29) | not wide, nls (17) |
|---|---|---|---|---|---|---|---|---|
| equation | 0.645 | 0.643 | 0.722 | 0.530 | 0.471 | 0.598 | 0.673 | 0.871 |
| with the line | 0.631 | 0.646 | 0.607 | 0.478 | 0.473 | 0.598 | 0.652 | 0.879 |
| old equation | 0.654 | 0.634 | 0.739 | 0.519 | 0.475 | 0.611 | 0.690 | 0.874 |
| old, with the line | 0.643 | 0.638 | 0.626 | 0.548 | 0.475 | 0.599 | 0.680 | 0.878 |
| Operon | 0.669 | 0.685 | 0.798 | 0.505 | 0.502 | 0.625 | 0.688 | 0.889 |
| PySR | 0.688 | 0.679 | 0.830 | 0.567 | 0.516 | 0.638 | 0.700 | 0.923 |
| TabPFN | 0.568 | 0.573 | 0.621 | 0.445 | 0.412 | 0.541 | 0.554 | 0.829 |
| boosting | 0.654 | 0.720 | 0.659 | 0.657 | 0.536 | 0.607 | 0.647 | 0.856 |
| ridge | 0.724 | 0.705 | 0.631 | 0.560 | 0.663 | 0.650 | 0.728 | 0.967 |
| lasso | 0.724 | 0.677 | 0.630 | 0.571 | 0.657 | 0.652 | 0.727 | 0.976 |
| spike and slab | 0.729 | 0.655 | 0.687 | 0.554 | 0.660 | 0.659 | 0.735 | 0.964 |

| new | gain over | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|
| equation | with the line | -0.014 | -0.027 to -0.005 | -0.021 to -0.007 | 0.00 | BEHIND |
| equation | old equation | +0.009 | +0.004 to +0.016 | +0.006 to +0.013 | 0.34 | ahead, amount open |
| equation | old, with the line | -0.002 | -0.010 to +0.007 | -0.007 to +0.003 | 0.01 | equal |
| equation | Operon | +0.025 | +0.004 to +0.046 | +0.012 to +0.038 | 0.93 | ahead by the amount |
| equation | PySR | +0.043 | +0.027 to +0.063 | +0.033 to +0.055 | 1.00 | ahead by the amount |
| equation | TabPFN | -0.077 | -0.096 to -0.060 | -0.089 to -0.066 | 0.00 | BEHIND |
| equation | boosting | +0.009 | -0.015 to +0.037 | -0.007 to +0.026 | 0.47 | open |
| equation | ridge | +0.079 | +0.050 to +0.116 | +0.059 to +0.102 | 1.00 | ahead by the amount |
| equation | lasso | +0.079 | +0.049 to +0.115 | +0.059 to +0.101 | 1.00 | ahead by the amount |
| equation | spike and slab | +0.083 | +0.055 to +0.119 | +0.064 to +0.105 | 1.00 | ahead by the amount |
| with the line | old equation | +0.022 | +0.011 to +0.041 | +0.015 to +0.033 | 0.99 | ahead by the amount |
| with the line | old, with the line | +0.011 | +0.003 to +0.029 | +0.005 to +0.021 | 0.57 | ahead, amount open |
| with the line | Operon | +0.038 | +0.018 to +0.061 | +0.026 to +0.052 | 1.00 | ahead by the amount |
| with the line | PySR | +0.057 | +0.037 to +0.083 | +0.044 to +0.073 | 1.00 | ahead by the amount |
| with the line | TabPFN | -0.062 | -0.083 to -0.045 | -0.075 to -0.051 | 0.00 | BEHIND |
| with the line | boosting | +0.023 | -0.004 to +0.054 | +0.005 to +0.042 | 0.83 | ahead, amount open |
| with the line | ridge | +0.093 | +0.064 to +0.130 | +0.073 to +0.116 | 1.00 | ahead by the amount |
| with the line | lasso | +0.093 | +0.063 to +0.130 | +0.073 to +0.116 | 1.00 | ahead by the amount |
| with the line | spike and slab | +0.097 | +0.068 to +0.134 | +0.078 to +0.120 | 1.00 | ahead by the amount |

| length, median of sets | |
|---|---|
| equation | 25 |
| old equation | 22 |
| Operon | 26 |
| PySR | 15 |

largest losses and gains of the new equation, squared: [('18ProductivityPrediction', -0.108), ('CSM', -0.07), ('colleges_usnews', -0.059), ('ctr23_california_housing', -0.041), ('1000-Cameras-Dataset', -0.036), ('pmlb_1027_ESL', 0.153), ('SAT11-HAND-runtime-regression', 0.161), ('Lisbon-House-Prices', 0.174), ('ames_housing', 0.225), ('SGEMM_GPU_kernel_performance', 0.244)]

# Cut by training rows (asked for after the result; descriptive, no new fit; real_next_cut.py)

"At the limit": more than 108 of the 120 reference seconds. Rows are capped at 1,200, so "above 1,000" says nothing about really large sets.

check, all: 0.0165

| training rows | sets | old | new | fits at the limit | sets better / worse by > .02 | improvement | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 to 500 | 49 | 0.534 | 0.514 | 57 of 245 | 12 / 1 | +0.019 | +0.009 to +0.034 | +0.012 to +0.028 | 0.95 | ahead by the amount |
| 500 to 1000 | 12 | 0.563 | 0.579 | 32 of 60 | 1 / 5 | -0.016 | -0.039 to +0.001 | -0.030 to -0.004 | 0.00 | BEHIND |
| above 1000, at most 1200 | 42 | 0.559 | 0.537 | 160 of 210 | 10 / 2 | +0.021 | +0.008 to +0.042 | +0.012 to +0.034 | 0.95 | ahead by the amount |
worse by > .02: [('18ProductivityPrediction', -0.108, 'n 958', '5 of 5 at the limit'), ('CSM', -0.07, 'n 150', '0 of 5 at the limit'), ('colleges_usnews', -0.059, 'n 622', '4 of 5 at the limit'), ('ctr23_california_housing', -0.041, 'n 1200', '5 of 5 at the limit'), ('1000-Cameras-Dataset', -0.036, 'n 829', '4 of 5 at the limit'), ('socmob', -0.026, 'n 925', '5 of 5 at the limit'), ('visualizing_soil', -0.024, 'n 1200', '5 of 5 at the limit'), ('pmlb_1028_SWD', -0.02, 'n 800', '0 of 5 at the limit')]
max secs / host factor 129.7752808988764 n range 32.0 1200.0

The middle group is worse (80% interval below 0, 95% holds 0), the larger group is not; 12 sets, chosen after the fact. 6 of the 8 sets that lose .02 or more have 4 or 5 folds at the limit, but so do many sets that gain. This fits a time problem, it does not show the sine step as the cause.

**Limit, known defect.** The sine step of the version run here (main_next.patch) can use up the search time on many rows; search-additive (083ecdea) and the auditor report that it costs laws at 1,800 rows. These sets have at most 1,200 training rows, so this result does not show that cost, and it is a result of the unrepaired version.

**Failed folds (found after the result).** A prediction that is not finite counts as the training mean. Old version, 3 folds: ctr23_abalone 0, pmlb_1027_ESL 2, california_house_price 2. New version, 1 fold: california_house_price 2 again. This makes part of the gain: ESL .296 -> .143 and abalone .544 -> .443. Without these three sets the main comparison is +.014 (95% +.006 to +.025): still a gain by the rule, a little smaller. The line has no such fold.

**Where the predictions that are not finite come from** (real_nonfinite.py). No row lies inside the training box; the proof (finite on the box) is not broken. In all of them an input is 0, outside its training range, and the equation has a pole at 0:

| version, fold | rows | input: value, training range | distance, training ranges | term |
|---|---|---|---|---|
| new and old, california_house_price 2 (same equation) | 1 of 300 | x13: 0, 2.178 to 2.868 | 3.16 | -6.85 / x13 (exp(-15.8 x13) would give 6e14 there too) |
| old, ctr23_abalone 0 | 1 of 300 | x4 (height): 0, .01 to 1.13 | .009 | ln(x4) |
| old, pmlb_1027_ESL 2 | 1 of 98 | x1 and x2: 0, 1 to 9 | .125 | ln(x1 x2) |

New version, all 86,596 held-out rows: 633 are outside the box in an input the equation uses; 34 predictions are more than one R beyond the training range of y, 25 of them outside the box and 9 inside (up to 1.66 R: finite, as proven, but the proof does not bound the size). Largest finite one: baseball-hitter fold 4, 415 R, outside (x8 = 19, training 41 to 14,053; term 1/x8 under exp).

So the guarantee holds as it is written, but "never blows up" is not true for new rows just outside the box: abalone is .009 of a range away.

**Recounted by the auditor** (grid-audit 27f27eb, audit/real_next_check.py, run here; output unchanged in results/real_next/recount.txt): the same means, main number, interval and cut by rows, with their own sums. New from it: 25 sets with 500 rows or more and at most 12 inputs show no gain, .572 -> .570 (+.002, 95% -.006 to +.014).

**To be quoted together:** main gain +.016 (+.014 without the three sets with failed folds); 12 sets with 500 to 1,000 rows: -.016 (-.039 to +.001), 1 better and 5 worse by > .02.
