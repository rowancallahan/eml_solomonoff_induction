# A sparse equation plus a dense normal remainder (idea on paper, nothing built)

**Model.** y = a + sum_k b_k root_k(x) + Z u + e, with Z the standardised inputs, u ~ N(0, (t2 / p) I), e ~ N(0, s2 I). Summed over u this is the present model with another noise covariance:

  y ~ N(a + F b, s2 V),  V = I + h Z Z' / p,  h = t2 / s2.

One new number, h. h = 0 is today's model; no roots and h > 0 is the dense hypothesis of `dense_check.py`. So one model covers sparse, dense and both. The equation stays the sparse part; the remainder is reported beside it as "many small linear effects, share of variance ...".

**Is it closed-form?** For additive graphs with normal noise, yes, given h. With one eigen-decomposition Z Z' / p = Q diag(d) Q' (once per data set), multiply y, the constant and every column of F by W = diag((1 + h d)^-1/2) Q'. Then the noise is s2 I again and the g-prior, a, b and s2 integrate out as now. Two changes to the score: the term -1/2 sum_i log(1 + h d_i), and the constant is no longer orthogonal to the roots after whitening, so it has to be projected out explicitly instead of by centring. The g-prior is then (F' V^-1 F)^-1 s2 g, i.e. unit information under the correlated noise: that is the natural reading, not a new choice.
- **Free constants inside roots:** the same least squares on whitened residuals, then Laplace as now.
- **Exp output with normal noise:** the same, if the remainder is added after the exp. **Lognormal noise:** remainder on the log scale, same algebra. **Poisson:** not closed-form; leave the remainder out there.
- **h:** a grid of about 6 values, as in class Linear, averaged with equal weights, plus h = 0 with prior mass 1/2. No tuning. That mass is a prior choice and has to be argued: 1/2 says "a dense part is as likely as none".

**Cost.** Once per data set: the eigen-decomposition, N^3 (N = 1,200: about a second) and Q'F for the candidate columns.
Per state: whitening a new column costs N^2 if it is not in the pool (1.4 million operations at N = 1,200, against N K^2 for the fit, some thousands), after that N per value of h. So a linear state costs about 7 times today's, one fit for each h. A state with inner constants re-evaluates its columns at every step of the least squares and pays N^2 each time: that is where it could become much slower.
Cheaper: search at one h (the best for the current state, updated between sweeps) and average over h only for the states that are reported. That keeps the search near today's speed for linear states. It changes proposals only, not the target, if the final scores use the full average.

**What could go wrong.**
1. *It can swallow weak terms.* A true term with a small coefficient is explained by u for free, while as a root it pays its bits. Expect fewer weak linear terms in the equation, not only on dense data. Nonlinear terms are safer: Z u contains none.
2. *With N < p, Z u can fit nearly anything*; then h and s2 are only told apart by the spectrum d. The evidence handles that, but expect flat posteriors of h.
3. *Predictions need u:* E[u | y] = (h / p) Z' V^-1 (y - a - F b). So a prediction uses all p inputs, and "the equation's prediction" and "the model's prediction" differ. Both must be reported.
4. *A new noise model for every score:* all fast scores (working response, centring, Gram matrices) must move to whitened columns. It touches the frozen files in many places; it is a new version, not a switch.

**Against the simple choice between graph and dense** (`dense_check.py`): that needs no change to the search and one extra score. The remainder is worth it only if data with both a few large terms and many small ones are common; the auditor's dense block (cells X and S) and the wide real sets can show that before anything is built: compare a graph fitted to y with one fitted to the residual of the dense fit.
