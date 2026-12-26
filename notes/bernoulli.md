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
