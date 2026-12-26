# Part 4: marks, fixed and committed before the run
Question: does ONE prior ("unknown" = "adaptive", page one of notes/theory_pure.md, bba2ebac) act like today's equation when the truth is sparse and rows are many, and like ridge or lasso when effects are many and rows few?
Program: check/pure_blind.py, plain terms only, all 4,096 subsets of 12 inputs summed exactly (no search, no sampler error, so any failure belongs to the prior).
168 cells x 40 sets: truth sparse (2 inputs), dense (all 12, normal), mixed (2 large, 10 small of a quarter the size); rows per input .5, 1, 2, 3, 10, 30, 100; signal variance / noise variance .3, 3, 100, 10,000; correlation 0 or .7^|i-j|. The two high ratios are chosen to attack the page's sentence "K of them together carry a signal of at most r times the noise", r <= 30.
Arms: adaptive; today (theory.md prior, g = N); linear_only (class Linear as the settings table describes it); uniform (1 / (p + 1) / C(p, k), the form in my task, page's coefficients); ridge and lasso, 10-fold cross-validation. best = most probable equation, avg = posterior average (linear, so the mean).
Error = squared prediction error / signal variance, capped at 2; per cell the mean over 40 sets. Ratio of two arms = ratio of the cell means, counted as worse only if the paired difference is also above 2 standard errors and above .001 (below that both predict perfectly).

| | mark |
|---|---|
| A1 sparse, >= 10 rows per input: the reported equation | adaptive names the same inputs as today in at least 90% of the sets; right inputs not more than 5 points less often |
| A2 the same cells: error of the reported equation | not worse than today by a factor above 1.1 in any cell |
| A3 dense: error of adaptive avg | not worse than the better of ridge and lasso by a factor above 1.1 in any cell |
| A4 sparse, <= 3 rows per input, avg | the same against the better of ridge and lasso |
| A5 mixed, all cells, avg | the same |
| A6 all cells | adaptive avg not worse than linear_only avg by a factor above 1.1 |
"In any cell" is strict on purpose: every failing cell is listed. Limits: 12 inputs, not 100; no formed terms.
