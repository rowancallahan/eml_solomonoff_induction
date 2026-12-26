# Yes / no noise (`noise = "bernoulli"`): a proposal for a possible next version
Patch `bernoulli/bernoulli.patch` on final-v3-fix 9db21775; final-v3 and final-v3-fix are not changed. Asked for by the owner ("update noise type"), relayed by the coordinator. No sealed or real data used.

## Model
y in {0, 1}, P(y = 1) = 1 / (1 + exp(-eta)), eta = a + sum b_k root_k. Only the linear output (top 0). Prior over equations p(G) unchanged.
**Prior on the numbers:** a flat, as in the other noise models. b ~ N(0, (N / w0) (F'F)^-1), F = the centred term columns, w0 = m (1 - m), m = mean of y. This is the g-prior with g = N, with the information taken at the constant model (weights at the mean, NOT at the fit). Reasons: it does not depend on the fit, it does not change when a term is rescaled, and it is proper. A free constant inside a term enters by its tangent column with the density of the same prior.
**What the prior says:** on average over the rows, K terms spread the logit with variance K / w0: standard deviation 2 sqrt(K) for balanced classes, more if one class is rare. m comes from the data, as the scale does in every g-prior.
**Separation:** the likelihood alone would send b to infinity; the prior keeps the mode finite. No guard is needed.
**Evidence:** Newton steps to the mode, then Laplace. An APPROXIMATION, unlike the closed form of normal noise.
**Search (proposals only, never the score):** the data linearised at the current equation, eta + (y - q) / (q (1 - q)) with weights q (1 - q), take the place of y; eta is cut to +-4 there.

## Marks, written before the runs
Tried before this was written: 4 single laws and 1 separated case, to get the code to run.
1. Laplace against brute-force integration, 80 cases, 1 or 2 terms, N = 30 to 200 (`check_bernoulli.py`): largest difference at most .5 nats, in separated cases at most 1.
2. Normal, lognormal and Poisson: every score, chain and answer identical bit by bit to 9db21775 (`check_off.py`).
3. 60 simulated sets (`bern_sim.py`): (a) right terms more often than today's normal noise on 0 / 1 and than every logistic lasso; (b) on the 40 sets with a curved term or product a lower log loss than the best lasso; (c) on the 20 linear sets a log loss at most .005 above the best lasso.
4. A false curved term or product in at most 2 of 40 purely linear sets.

# Results: ALL MARKS MET
**Size:** 51 lines added, 23 removed, in model.py, infer.py and bench_unified.py; about 25 of them are the fit itself (`Model.logit`).
**1. Evidence:** largest error of Laplace .110 nats (60 ordinary cases; mean -.07 at N = 30, -.01 at N = 200, always a little too low), .087 in 20 separated cases. Tested for terms without a free constant only.
**2. Other noise models:** 10 of 10 data sets identical bit by bit.
**3 and 4. Simulation**, 60 s per fit, median 14 s (results/bernoulli/sim_report.md):
| | sets | bernoulli | normal on 0 / 1 (today) | lasso x | lasso x, 1 se | lasso library | lasso library, 1 se | true law |
|---|---|---|---|---|---|---|---|---|
| right terms, linear | 20 | **20** | 18 | 1 | 11 | 0 | 0 | |
| right terms, one curve | 20 | 8 | 8 | 0 | 0 | 0 | 0 | |
| right terms, one product | 20 | **19** | 16 | 0 | 0 | 0 | 1 | |
| right terms, all | 60 | **47** | 42 | 1 | 11 | 0 | 1 | |
| log loss, all | 60 | **.4042** | .4216 | .4545 | .4679 | .4219 | .4268 | .3940 |
| Brier, all | 60 | **.1298** | .1353 | .1489 | .1529 | .1358 | .1366 | |
| false curve or product | 40 linear | 0 | 4 | - | - | 40 | 39 | |
| any term where there is no signal | 10 | 0 | 0 | 10 | 10 | 10 | 10 | |

Mark 3a: 47 against 42 and 11. 3b: -.016 against the best lasso, better in 34 of 40. 3c: .005 BELOW the best lasso. 4: 0 of 40.

## What the numbers do not show, and known faults
- **Right terms against today's normal noise is a small lead:** 8 sets won, 3 lost. The clear gain is in the probabilities.
- **Curves are hard to see in yes / no data:** 8 of 20, no better than normal noise. In all 13 misses the equation found scores HIGHER than the truth (.2 to 6.3 nats), so the search is not at fault: mostly a plain x where ln, sin, 1/x, exp or a square was true, 8 of the 13 with 200 rows. It then reports a straight line with no word that a curve is open; the near-tie note does not run for this noise.
- The simulated laws are of our own kind (a few strong terms from the library, independent uniform inputs). Lasso is judged on exact selection, which it is not built for; log loss is the fair comparison.
- `pred` returns the logit; the probability is `bench_unified.prob(st, X)`.
- y has to be exactly 0 and 1, both present; anything else stops with an assert. Rare classes, correlated inputs, missing values and more than 20 inputs are untested.
- No line on "many small effects", no intercept test. Rows are taken as independent; grouped rows (families on the Titanic, compounds of one element) make it too sure.
- The evidence is comparable between equations of this noise only, not with normal noise.

**Use:** `git apply bernoulli/bernoulli.patch` in a checkout of 9db21775, then `bench_unified.fit(X, y, "bernoulli", budget=120.)[1]["say"]`.

# For the version `next`: the two extra lines (`bernoulli/next.patch`). Marks, written before the runs
The owner allowed the noise type to be added as a noise family (relayed by the coordinator).
- **Many small effects:** all inputs at once, b ~ N(0, lam / w0) on the standardised inputs, lam averaged over the same 6 ratios as for normal noise; Newton + Laplace in the span of the inputs. Its evidence is compared with log Z of the equations at equal odds, as before. The sentence "about x% of such leads were right" is left out: it was estimated for the other noise models only.
- **Near-tie note:** the same procedure, linearised at the fit with known weights; every candidate that is shown has its exact score.
5. (a) the line leads on at most 3 of the 60 simulated sets with a short law; (b) on at least 14 of 20 sets where all of 20 or 40 inputs have a small effect. The near-tie note gets no mark: how often it names the true term on the 13 misses is reported.
6. Normal, lognormal and Poisson identical bit by bit: the 10 cases of `check_off.py`, and whole fits on 10 open family sets (`check_old.py`; first 300 rows, no time limit; 2 of them turned into counts for Poisson).
Tried before: 2 single sets, and the evidence of the small effects against a grid in 4 cases with 1 or 2 inputs (.014 to .039 nats too low).

## Result of 5 (results/bernoulli/lines.jsonl; the 60 equations are the same as in the run above)
- **5a FAILED: the small-effects line leads on 12 of 60 sets with a short law (mark: 3).** Leads up to 7.5 nats, so odds up to about 1,800 : 1, and wrong. 9 of the 12 have only 5 inputs, 2 to 4 of them real: there "all inputs" is nearly the true law. Normal noise has the same weakness (38 of 200 in its own text). The equation still predicts better on these 12 (.400 against .407).
- 5b met: it leads on 20 of 20 sets with many small effects, by 12 to 66 nats, and predicts better there (.546 against .585).
- The rule was not changed after this. The output says it in words: "A short law may still be true: 12 of 60 simulated sets with one gave this answer too, mostly where 2 to 4 of only 5 inputs mattered."
- **Near-tie note:** it appears on 4 of 60 sets, on 1 of the 47 right ones. Of the 13 misses it names the true term in 2. It only lists terms within odds 3 : 1; the other missed curves score lower than that, so silence does NOT mean that a curve is ruled out. Slowest .2 s.
