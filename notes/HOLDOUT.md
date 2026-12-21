# Held-out test set (FROZEN 2026-12-21)

**Freeze rule.** Used exactly once, at the very end, to check we did not overfit the benchmarks. No method runs on `data/holdout/`
until the owner says so; no tuning, noise-term choice or prior change may use it; no regeneration or edit of `holdout.py`, the
`.npz` files or `manifest.json` after this commit (any change = new manifest hash = holdout void). Verify with
`python holdout.py check` (regenerates in a temp dir, asserts all 62 sha256 equal the manifest; needs numpy 2.5.3).
**manifest.json sha256: `f88a9b1dbb8ca3e123fbe590d56c2dcf0ae69e8155573344794596debbc6dc32`.**

**Contents (62 datasets, seeds 900000 + index).** Each `.npz`: `X, y` (train), `Xt, ft` (noiseless truth on a test grid:
2000 pts in the box; 500 for regression), `Xe, fe` (extrapolation: 1000 pts, each input in [hi, hi + 25% of range]; regression: 300 pts,
same covariance, sd x2); regression files also `beta`. Truth = noiseless mean (for log-link GLMs, exp(eta)).
- 41 equations, none in bench_classic / bench_wide / bench / pde_ode / bench_linreg: 12 Feynman (Lorentz x', lens, law of
  cosines, interference, dipole, paramagnet, N-slit, ...), 11 biology / pharmacology (Emax n=1.8, Weibull survival and growth,
  Gompertz N0/K, von Bertalanffy, uncompetitive / noncompetitive inhibition, two-site binding, 1-compartment IV, Ricker, lognormal pdf),
  7 chemistry (2nd-order kinetics, Eyring-like, van der Waals, competitive Langmuir, Debye-Hueckel, Beer transmittance, Antoine),
  4 ecology (Beddington-DeAngelis, competition, two-substrate Monod, Holling III), 7 ODE right-hand sides (SIR, van der Pol,
  Roessler, Brusselator, FitzHugh-Nagumo, Lorenz, Holling predator-prey) sampled as static regressions of the derivative on the state.
  Mix of easy / hard; log-link candidates (Weibull, Gompertz, Beer, Antoine, Ricker), interactions, trig. N = 300.
- Noise per dataset is in the manifest: default normal, sd = 5% of rms(f); t3 (3 sets, 5% scale); LogNormal(ln f, sigma) (6 sets,
  sigma .1-.15); Poisson (2 count sets, scale inside f).
- 21 regression variants, intercept 1, |beta| ~ U(.5, 2), SNR = var(f)/var(noise): AR(1) rho .3/.6/.9 and block (blocks of 10, rho .6)
  at p=200, n=200; SNR 1/2/5/20 (AR .5, p=200, n=300); p = 50/200/2000 at n=300 with 5% active (3/10/100); p > n: n = 30, 80 with
  p = 200, 2000 and k = 5 (5% of p is infeasible at n=30, same as bench_linreg); 1 or 2 interactions 1.5 x_a x_b (p=200, n=400, SNR 20);
  Student t noise df 3 and df 2 (scaled by sd/sqrt(3); df 2 has infinite variance, so the SNR is nominal); Poisson and LogNormal(sigma .3) GLMs
  with log link (p=50, n=500, k=5, |beta| ~ U(.2, .5)).

**Why.** The benchmarks were used while building the model, so they are tuned against. These equations and designs span the same
families (physics, biology, wide / correlated / p > n regression, noise terms) without having been looked at.
