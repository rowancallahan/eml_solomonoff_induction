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

## For the owner: this REPLACES the number prior, for every graph
Today every coefficient has Zellner's prior with g = N, one fixed scale. The proposal replaces it in every graph, also in those with no linear part; it does not add an option. The new prior is b ~ N(0, tau sigma^2) on standardised columns, tau averaged over a fixed grid.
- **Why:** with g = N the evidence saturates once N x (residual share of the variance) falls below about 1, so very good fits are hardly told apart; and the linear part already used the other prior, so one equation had two scores.
- **Correlated columns:** g = N shrinks along the data, so large opposite coefficients on two near copies cost nothing extra and only the number of terms counts; the new prior is the same in every direction, so such pairs are penalised, and a second near copy with a modest coefficient costs less than an independent term.
- Every stored log score changes; old and new scores must not be compared.

## Fresh test, fixed before any result of Ag / Bg was seen
- The 100 development sets only decide "goes on or stops" (Ag or Bg at least as good as A in right answers and in mean mse). The mismatch was found on them, so they are not evidence.
- If an arm passes: at least 100 new sets, seeds from 781,000, the same mixture of suites as the 100; A rerun next to the new arms at the same load, nothing else running; same limit (120 reference seconds, max_gb 3.5).
- Pass mark: right answers not lower than A AND mean relative squared error (capped at 1, no answer = 1) not higher than A. Intervals are reported, but the mark is on the point values.
- Added before any Ag / Bg result was looked at: 20 further sets with NO noise (y = f exactly, truths drawn by bench_rand.sim_rand / rand_classic from seeds 781,500-781,519, N and p as drawn, nonlinear truths only: a linear draw is replaced by the next seed from 781,520), reported separately and not part of the pass mark.
- Reported separately: the high-SNR part = sets where N x (residual variance of the refitted truth / variance of y) < 1, computed from the data and the truth, not from any arm's answer.

## One scale rule (linear.slab), arms Ag = A + rule, Bg = B + rule + dense term as size k = p (mass 1 / (p + 1)^2, the rest for the few-term sets)
b ~ N(0, tau s2 I) on standardised roots, tau averaged over the same grid for every graph. Averaging Zellner's g over the grid was close but not equal to the linear part (176.4 against 175.8), so graphs take the linear part's own prior.
- Same linear equation, same score: asserted in graph_eml.fast and check_shape.py scale (worst difference 1e-10; also = the multivariate t density).
- Not linear in the mean (exp output, Poisson, plain output with lognormal noise): the same formula on the tangent at the one mode. exp output against numerical integration: within .02 nats in 4 cases (N 50-300). Lognormal noise with plain output, Poisson plain and Poisson exp: within .05 nats in 5 cases (check_shape.py scale).
- A constant inside a tree still costs 1/2 log(1 + N), at every scale.
- Families among the 100 development answers of A: linear in the mean 69, inner constants only 18, exp output 8, plain output with lognormal noise 4, Poisson 2 (102 rows, two data sets beyond the 100).

## Step 1b, final (old evidence, before the scale rule; results/shape/main_joint.jsonl, main_tables.txt)
Repeated-shape suites, 40 data sets each, seeds 780,000-780,039; linear answers by the joint MAP:
| suite | arm | mse | mae | right | extra roots | roots | nodes |
|---|---|---|---|---|---|---|---|
| rep_fn | A | .0059 | .050 | 13 | .12 | 3.65 | 6.9 |
| rep_fn | L | .0102 | .059 | 11 | .65 | 4.22 | 7.2 |
| rep_fn | B | .0100 | .056 | 19 | .65 | 4.42 | 7.5 |
| rep_prod | A | .0319 | .084 | 34 | .00 | 4.12 | 10.6 |
| rep_prod | L | .0556 | .146 | 25 | 1.02 | 5.38 | 10.2 |
| rep_prod | B | .0491 | .132 | 27 | 1.02 | 5.40 | 10.6 |
- **The price, B - L:** right +11 / -1 over the 80 (rep_fn +8 / -0, rep_prod +3 / -1), error unchanged within noise (rep_fn -.0003 [-.0008, +.0003], rep_prod -.0065 [-.0184, +.0000]). So where shapes repeat it finds the right equation more often; it does not predict measurably better.
- **Against speed, B - A:** rep_fn right +6 / -0, mse +.0041 [-.0003, +.0110]; rep_prod right +2 / -9, mse +.0173 [-.0051, +.0413]. L loses the same 9 or so: the loss comes with the linear part (12 of B's 40 rep_prod answers are linear), not with the price.
- The two suites were built to favour the shape price. On the mixed 100 the price was +4 / -3.

## Ag / Bg on the development sets (101 sets; decides only "goes on or stops")
| arm | mse | mae | right (suite rule) | right (true structure everywhere) | extra roots |
|---|---|---|---|---|---|
| A | .0102 | .042 | 52 | 51 | .18 |
| Ag = A + scale rule | .0135 | .044 | 60 | 52 | .17 |
| B | .0130 | .052 | 48 | 47 | .37 |
| Bg = B + scale rule + dense k = p | .0100 | .040 | 63 | 55 | .32 |
- The suite rule of nguyen is "error < 1%"; most of the gains there are close imitations, not the true equation. With the true structure asked everywhere, Bg - A is +8 / -4 and Ag - A is +3 / -2.
- Ag fails the mark on mse, by one data set (rand_rand 143, at the time limit): it stops. Bg passes narrowly: mse -.0002 [-.0026, +.0021].

## Fresh test, details fixed before the run (code: frozen_scale_md5.txt; shape_bench.py suites fresh, noiseless)
- Arms A and Bg only. 200 sets, seeds 781,000-781,199, the mixture of the 101 development sets (x 2), arms next to each other, nothing else running. Plus 20 noiseless sets, reported separately, not in the mark.
- Right = the true structure (refit to 1e-6) in every suite, nguyen included. Linear answers of Bg: joint MAP of (subset, dense).
- Mark: Bg right >= A right AND Bg mean mse <= A mean mse (capped at 1, no answer = 1), point values. If both arms were equally good the mse part alone would pass about half the time, so a narrow pass or a narrow failure says little; the intervals are given.
- High SNR = N x (noise share of var y) < 1, from the generating noise level (not from a refit as written above): 70 of the 200; 8 gamma-noise sets have no single level and count as not high.
- nguyen, autofe and odd have a fixed list of truths, so there only the inputs / noise are new (nguyen: only the noise); random, poly, rep_* draw new truths.

## Fresh test: Bg FAILS the mark (tables: results/shape/fresh_tables.txt, script shape_fresh.py)
| part | n | mse A | mse Bg | Bg - A (95%) | mae A | mae Bg | right A | right Bg | gained / lost | extra roots A / Bg |
|---|---|---|---|---|---|---|---|---|---|---|
| all (the mark) | 200 | .0714 | .0727 | +.0013 [-.0152, +.0188] | .114 | .111 | 96 | 104 | +12 / -4 | 2.40 / 2.82 |
| high SNR | 70 | .0437 | .0329 | -.0108 [-.0381, +.0059] | .060 | .050 | 34 | 37 | +6 / -3 | 3.05 / 3.92 |
| rest | 130 | .0863 | .0941 | +.0078 [-.0126, +.0317] | .143 | .144 | 62 | 67 | +6 / -1 | 2.20 / 2.48 |
| noiseless (outside the mark) | 20 | .0134 | .0119 | -.0015 [-.0037, -.0001] | .041 | .027 | 12 | 12 | +3 / -3 | .09 / .64 |
- Right: pass (104 >= 96; 12 against 4 is p = .08 two-sided, so not established either). Mse: fail (.0727 > .0714). The rule needs both. The interval is wide on both sides: the test shows neither that Bg is worse nor that it is as good.
- What moves the mean are a few random draws near the cap, both ways (781,026 for Bg; 781,043, 781,050 for A). 781,043: Bg returns an equation with a pole inside the input range (uncapped mse 3.6e5).
- Gains in right equations: sums of ln / Hill terms (+6 / -0), polynomials (+2 / -0). No gain on sums of products (+0 / -1): 6 of the 22 answers there are linear; in 3 of them speed is clearly better (781,162, 781,165, 781,169), in 2 it is clearly worse. Not traced; the one-extra-term check is the first suspect.
- Bg uses more terms (extra roots 2.82 against 2.40).
