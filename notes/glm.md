# GLM families for the EML network

`model.py` now takes `family=`, with the link folded in:
- `studentT` / `gaussian`: identity link;
- `lognormal`: StudentT on log y;
- `poisson`, `negbin`, `gamma`: mean exp(η);
- `bernoulli`: logit link.

In every family η = a + Σ z_k b_k Re T_k(x).

`infer.score` fits a, b for a fixed structure by IRLS (Fisher scoring with step halving). It also does ML for the dispersion (σ², NB θ, gamma shape). The score is max log-lik − (k/2) ln N − bits·ln 2. Coefficient sds come from the inverse Fisher information. On true features, the IRLS output matches statsmodels exactly for Poisson, Bernoulli and Gaussian. NB and gamma agree to within about 2% in the sds: statsmodels uses the Pearson scale for gamma and the joint (β, α) Hessian for NB. A fit that fails to converge drops out of the search (logp = −∞). The best net's fit is asserted to have converged.

Run: `python glm_demo.py`. It takes about 4 min per experiment on 4 CPUs (32 SVI restarts, then snap, polish, merge). It writes `results/glm.jsonl` and `figures/glm_fits.png`. Each experiment uses one simulated dataset (seed 0), plus a held-out set of the same size.

## Results

Column guide:
- **θ ± sd** is in the oracle's parametrisation. It is computed only when the recovered terms span exactly the true features.
- **sd/boot** is our Fisher sd ÷ the empirical sd over 200 refits of the recovered structure on fresh data from the truth. A value of 1 means the sds are calibrated.
- **Held-out**: log-lik per observation, as the gap to the true model (smaller is better).

| family | true formula | recovered (top net, P) | coef ± sd vs truth | oracle GLM (true features) | linear-feature GLM | sd/boot | held-out gap: ours / oracle / linear |
|---|---|---|---|---|---|---|---|
| Poisson | λ = 2 x^1.5 | ln λ = a − 1.63(e − ln x), **exact** (0.48) | exp 1.633±0.062 (1.5); ln c 0.552±0.051 (0.693) | identical: 1.633±0.062 | ln λ = −0.25 + 0.91x | 1.04 | .0008 / .0008 / .051 |
| Poisson | λ = exp(0.5 + 1.5e^−x) | ln λ = 0.60 + 0.078[exp(e−x) − ln x] **wrong** (0.43) | – (implied e^−x coef 1.18) | 1.491±0.066, 0.497±0.031 | −0.33x | 1.07 | .0037 / .0008 / .067 |
| Poisson | λ = 2 x1x2/x3 | 0.933 ln x1 + 0.973 ln x2 − 0.922 ln x3 − 0.011 e^{x3} **≈ right, extra term** (0.25) | – | 0.93±.04, 0.97±.04, −1.00±.03 | 0.55, 0.58, −0.71 (on x) | 0.93–0.99 | −.002 / .0008 / .054 |
| Bernoulli | logit = −2 + 2 ln x1 + x2 | −1.65 + 2.29 ln x1 + 0.171 e^{x2} **wrong (x2 → e^{x2})** (0.12) | – | −2.43±.24, 2.27±.18, 1.16±.12 | −4.04 + 1.55x1 + 1.15x2 | 1.06, 0.98 | .0014 / .0038 / .010 |
| NegBin | μ = 3 x^−1.2, θ=2 | ln μ = a + 1.18(e − ln x), **exact** (0.72) | exp −1.179±0.058 (−1.2); ln c 1.088±0.038 (1.099); θ̂ 1.88 | identical | −0.94x | 1.01 | .0000 / .0000 / .026 |
| Gamma | μ = 10 e^{−2/x}, k=5 | ln μ = 2.31 − 0.133·e^e/x, **exact** (0.32) | −2.008±0.047 (−2); 2.305±0.038 (2.303); k̂ 5.84 | identical | +0.93x | 0.91 | .0095 / .0084 / .22 |
| Misspec: Poisson data, gaussian family | λ = 2 x^1.5 | E y = −2.52 + 4.44 ln(e^x − ln x) **wrong, uninterpretable** (0.74) | – | (Poisson oracle 1.474±0.056) | – | 0.98 | .0043 / .0031 / .013 (scored as Poisson) |

## What works

- **When the true structure lies in the depth-≤3 library and is not tied with a same-cost alternative, recovery is exact.** This held for Poisson power, NB and gamma. In those cases we found the oracle GLM's model *without being told the features*. The coefficients and sds are then identical to the oracle (same MLE). The sds are calibrated: Fisher sd ÷ bootstrap sd is 0.91–1.07 in every family. The truth falls within 1–3 sd: the Poisson-power exponent is 2.1 sd off, but the oracle has the same miss, so it is sampling noise.
- **The linear-feature GLM is the clear loser on every task.** Its held-out deficit is 0.01–0.22 nats/obs, and the worst case is gamma, where a log-linear in x badly misses the saturating 10e^{−2/x}. Our net is within 0.004 nats/obs of the oracle everywhere except gamma (0.001 behind the oracle).

## Where it fails (be critical)

1. **Exp-decay: a same-cost twin wins, and the cause is the data, not the search.** The tree exp(e−x) − ln x uses the same leaf count (same bits) as the true exp(e−x) − ln 1. It reaches 1.04 nats *higher* train log-lik than the true structure. So BIC + bits correctly prefers it on this sample. With λ in [1.7, 7.4] and N = 1000, ln x and e^{−x} cannot be told apart. Held-out we lose 0.003 nats/obs to the oracle. The implied e^{−x} coefficient (1.18) is biased because ln x absorbs part of the effect.
2. **Gravity: a free extra feature.** The trees exp(x3) − ln x_i and e − ln x_i cost the same bits, because a leaf costs log2(L+1) bits whether it is 1 or x3. So two terms sharing exp(x3) give a 4th direction at no extra parameter cost. The ln coefficients are right (0.93, 0.97, −0.92 vs oracle 0.93, 0.97, −1.00), but the structure check fails, and the sd mapping to θ is not available. A cheaper prior on the constant leaf, or penalising per *distinct* feature, would fix this. Not implemented.
3. **Bernoulli: the prior overrides weak data.** The true structure has 1.42 nats higher train log-lik. But x2 needs the depth-2 tree e − (e − x2), which costs 2.6 bits = 1.8 nats more than the depth-1 eml(x2, x1) = e^{x2} − ln x1. Binary data carry little information per observation, so at N = 1000 the bits prior wins and returns e^{x2} instead of x2. Held-out it is still *better* than the oracle fit (the oracle's own MLE is noisy: −2.43, 2.27, 1.16). The coefficient on ln x1 (2.29) is fine. This is the clearest case where "linear term costs depth 2" hurts. Adding x itself as a cheap primitive would fix it.
4. **Misspecification (Poisson counts fit with a gaussian family on y).**
   - **Structure:** the identity link has no tree for x^1.5, so the search returns 4.44 ln(e^x − ln x), an accurate curve with no interpretable exponent. The Poisson family recovers the exponent directly.
   - **Mean prediction:** survives (held-out Poisson log-lik within 0.001 of the oracle).
   - **sd of the single coefficient:** happens to be about right (0.98 of bootstrap).
   - **Predictive uncertainty:** wrong, because σ̂² = 5.4 is constant while the true variance is λ ∈ [0.7, 10.4]. Nominal 90% intervals cover 99.9% at x = 0.5 and only 79% at x = 3.
   - **Takeaway:** choosing the family changes *which formula is found*, not just the error bars.
5. **Posterior mass is spread.** The top net has P = 0.12–0.74. The rest sits on near-equivalent trees, as in failures 1–3. Report the top-few list, not a single formula.
6. **Single dataset per experiment.** These are anecdotes, not recovery rates. A rate needs about 20 seeds × 7 tasks × 4 min ≈ 9 CPU-hours (GPU-friendly).
7. **NB sds treat θ as known**, which is asymptotically fine because β and θ are orthogonal. The sds still agree with statsmodels to 3 decimals.

## gplearn

Not run. gplearn's fitness is MSE/MAE-type on y. A Poisson or logistic fit would need a custom `make_fitness` that wraps the program in exp/sigmoid and fits no dispersion. It also has no coefficient sds. So it cannot do these GLM tasks natively.
