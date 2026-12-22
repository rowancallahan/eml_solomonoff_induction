# One framework (branch one-framework): working notes. A proposal, nothing here is adopted.
Arms: A = speed 0de6748, L = core-linear unchanged, B = shape code (one price). 120 reference seconds, 4 fits in parallel, max_gb 3.5. Rows: results/shape. Tables: shape_map.py, then shape_bench.py table.

## Findings so far
- **Price (B - L), 100 data sets, development data:** mse -.0049 [-.0141, +.0012], right +4 / -3. Undecided. The mixed batch was stopped at this prefix after looking at it.
- **Against the shape price: nguyen9.** On 2 seeds B returns sin(x1^2) + sin(x2^2) + x1; A and L return the true sin(x1) + sin(x2^2). A second copy of a shape costs only its inputs, so a repeated shape is cheap even when it is wrong. Not patched.
- **Evidence mismatch (inherited from core-linear).** Graphs use g = N, the linear part averages over tau in .01..30 (g = N tau). At high SNR the same equation scores 50-90 nats higher in the linear part (shape_scale.py). fair_term 93 is answered "linear" because of this.
- **Gate.** Of the 5 linear answers of B where A is nonlinear, 3 are stopped by the one-extra-term check although A's equation scores 31-43 nats higher; 1 is the evidence mismatch; 1 is a near tie (shape_trace.py).
- **Dense term as size k = p** (linear.DENSE_K): on the 20 linear answers right 7 against 6, same mse, 2.6 against 2.95 terms.
- **Reporting:** the MAP subset without its dense part is misleading (B .061 instead of .013); the joint MAP of (subset, dense) is used.
- **Noise budget** (budget_check.py): right by margin < 0: 7 of 67, 0-10: 3 of 13, 10-100: 11 of 44, 100-300: 23 of 40, > 300: 36 of 57. A version from fitted quantities only was too weak and was removed.

## One scale rule (linear.slab), arms Ag = A + rule, Bg = B + rule + dense term as size k = p (mass 1 / (p + 1)^2, the rest for the few-term sets)
b ~ N(0, tau s2 I) on standardised roots, tau averaged over the same grid for every graph. Averaging Zellner's g over the grid was close but not equal to the linear part (176.4 against 175.8), so graphs take the linear part's own prior.
- Same linear equation, same score: asserted in graph_eml.fast and check_shape.py scale (worst difference 1e-10; also = the multivariate t density).
- Not linear in the mean (exp output, Poisson, plain output with lognormal noise): the same formula on the tangent at the one mode. exp output against numerical integration: within .02 nats in 4 cases (N 50-300). Poisson and lognormal-plain use the same code but were not integrated numerically.
- A constant inside a tree still costs 1/2 log(1 + N), at every scale.
- Families among the 100 development answers of A: linear in the mean 69, inner constants only 18, exp output 8, plain output with lognormal noise 4, Poisson 2 (102 rows, two data sets beyond the 100).
