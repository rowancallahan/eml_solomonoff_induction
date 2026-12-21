# Learning ODEs/PDEs with the wide EML layer (`pde_ode.py`)

**Pipeline.**
1. Simulate (or load) data and add Gaussian noise: 1% of the state's sd.
2. Estimate derivatives.
   - Noisy data: Savitzky-Golay (SG), i.e. local polynomial fits, the same idea as PDE-FIND's polynomial interpolation.
     ODEs use window 31, cubic. PDEs use x window 31, degree 6 (periodic wrap) and t window 11, cubic.
   - Clean PDE data: spectral x-derivatives and SG(5,4) in t.
   - SG errors are correlated over the window, so the regression uses every 10th time point (ODE) or every 8th x point (PDE).
     Without this thinning the Gaussian likelihood is overconfident and the posterior adds junk terms.
3. Regress u_t on the `wide_eml` library over the state (ODE) or over (u, u_x, u_xx[, u_xxx]) (PDE), with identity link.
   - Library: depth ≤ 2 EML trees plus monomial units (≤ 2 variables).
   - The posterior is the exact score of enumerated sparse sets with rational snapping.
4. Integrate the top equation forward.
   - ODEs: from a **new initial condition**, outside the training range where possible.
   - PDEs: from u(t=0), past the training window. Spectral method of lines with RK45.
   - The error is the relative L2 error against the truth (PDEs: only the extrapolation window).

**Changes made to get here:**
- **Leaves added as columns.** In `wide_eml` a bare x_j only enters as e − x_j (11 bits), which costs more than exp(x_j) (7 bits).
  So exp(u_xx) − 1 ≈ u_xx aliases won: Fisher-KPP came out as 0.25·e^{u_xx} + 0.25·u_xx.
- **Negative powers restricted.** Monomials with negative powers of a variable that gets near 0 (u_x, u_xx, a soliton's u) are dropped.
  Before this, KdV picked u_x³/u.
- **Evidence bug fixed (`wide_eml.exact`).** The Occam factor used the *marginal* coefficient sd's.
  A nearly collinear extra column inflates those sd's, which lowers the cost of every term, so junk terms became cheap
  (logistic, log form: 3 terms beat the true 2 by 6.7 nats while RSS improved by only 0.3%).
  - Added `W.JOINT_EVIDENCE`, which uses the exact Gaussian evidence with the joint LS covariance. `pde_ode.py` sets it to True.
  - The default is False, so the published wide benchmark stays reproducible. **It should be rerun with True.**
- **Optional Fourier unit.** eml(i·ω·x_j, 1) = e^{iωx_j}, which adds columns cos ωx_j and sin ωx_j for ω ∈ {1, 2, ½}.
- **Log form** for positive states: d ln x_i/dt = Σ b_k T_k, fitted as x_i' = a + x_i·Σ b_k T_k.
  This is weighted least squares in log space with weight x_i², which is correct when the noise is on x_i'.

**Baseline.** pysindy 2.1 STLSQ on the same derivative estimates and the same rows.
- Threshold 0.05 for ODEs, 0.02 for PDEs; alpha 1e-5.
- Libraries:
  - ODEs: polynomial, degree 3.
  - Pendulum: polynomial (degree 1) + Fourier (2 frequencies).
  - PDEs: degree-2 polynomials in (u, u_x, u_xx[, u_xxx]).
- Not tuned per system.

All runs use one noise draw (seed 0). Raw results are in `results/pde_ode.jsonl`. The full run (`python pde_ode.py`) takes about 40 min on 4 cores; the KdV integration dominates.

## Results

Columns:
- **coef err** = mean relative error over the true terms, from the all-free LS refit of the top structure (comparable to PDE-FIND).
- **struct** = the significant terms of the top formula are exactly the true ones.
- **mass** = posterior mass of the top formula.
- **pred err** = relative L2 error of the integrated equation: from a new IC for ODEs, over the extrapolation window for PDEs.

| system (pred. test) | true | top posterior equation (mass) | coef err / struct | pred err | pysindy equation | coef err / struct | pysindy pred err |
|---|---|---|---|---|---|---|---|
| exp decay (x0 2 → 8) | x' = −0.7x | −0.6942x (.97) | 0.84% ✓ | 0.58% | −0.6983x | 0.24% ✓ | 0.17% |
| logistic (0.5 → 15) | 1.3x − 0.13x² | 0.955 + **ln x** + 0.274x − 0.0060x³ (.38) | ✗ | 1.2% | 1.304x − 0.1306x² | 0.37% ✓ | 0.12% |
| logistic, log form | d ln x/dt = 1.3 − 0.13x | 1 + 0.264 ln(e − ln x) − 0.077x (.29) | ✗ | 1.6% | (same as above) | | |
| damped oscillator ((2,0) → (−1,3)) | x' = v, v' = −4x − 0.3v | v (.98); −**4**x − 0.2966v (.90) | 0.79% ✓ | 0.64% | v; −3.991x − 0.2959v | 0.80% ✓ | 1.0% |
| Lotka-Volterra ((2,1) → (0.5,1.5)) | x' = ⅔x − 4⁄3xy, y' = xy − y | **⅔**x − **4⁄3**xy (.33); **1**xy − **1**y (.97) | 0.15%, 0.18% ✓ | 2.5e-15 | x' gets 7 terms (wrong); y' correct | 16% ✗ | 25% |
| Lotka-Volterra, log form | d ln x = ⅔ − 4⁄3y, d ln y = x − 1 | **⅔** − **4⁄3**y (.33); −**1** + **1**x (.97) | 0.15%, 0.18% ✓ | 4.2e-15 | (same as above) | | |
| pendulum, no sin unit (θ0 2 → 2.6) | θ'' = −9.81 sin θ | −9.459θ + 1.269θ³ (.85) | ✗ | 109% | −7.10θ + 0.665θ³ − 0.097θω² | ✗ | 103% |
| pendulum + Fourier unit | same | **−9.807 sin θ** (.98), sd 0.025 | 0.03% ✓ | 0.14% | −10.06 sin θ + 0.149θ + 0.062 sin 2θ | 2.5% ✗ | 18% |
| heat (train t ≤ 1, to t = 4) | u_t = 0.37 u_xx | **0.3673 ± 0.0020** u_xx (.99) | 0.74% ✓ | 0.17% | 0.3673 u_xx | 0.74% ✓ | 0.17% |
| Fisher-KPP (t ≤ 6, to 20) | 0.5u_xx + u − u² | **½**u_xx + **1**u − **1**u² (.56) | 0.25% ✓ | 4e-7 (= true eq.) | 6 terms (u·u_xx, u_x², u_xx² extra) | 1.6% ✗ | 0.18% |
| Fisher-KPP, log form | d ln u = 0.5u_xx/u + 1 − u | 7 junk terms incl. e^{u_xx}, u_xx³ (.65) | ✗ | 4.2% | (id form) | | 0.30% |
| Burgers, PDE-FIND data, clean (t ≤ 4, to 10) | −u·u_x + 0.1u_xx | −**1**u·u_x + 0.1000u_xx + two ~1e-5 terms (.98) | 0.0027% (✗: 2 tiny extras) | 1.8e-5 | −u·u_x + 0.09999u_xx | 0.0064% ✓ | 2.9e-5 |
| Burgers, 1% noise | same | −**1**u·u_x + 0.1031u_xx + 0.0032u_xx·u_xxx + 7e-5u_xxx³ (.43) | 1.7% ✗ | 1.5% | −u·u_x + 0.1042u_xx | 2.1% ✓ | 1.1% |
| KdV, PDE-FIND data, clean, low-pass \|k\| < 6 (t ≤ 10, to 20) | −6u·u_x − u_xxx | −**6**u·u_x − **1**u_xxx (.997) | 0.023% ✓ | not finished (5-min RK45 cap); the snapped eq. *is* the true eq. | −5.89u·u_x − 0.989u_xxx + 4 small terms | 1.4% ✗ | not finished |
| KdV, 1% noise | same | −8u²u_x − 0.48u_x − 3.5u_x·u_xx − 0.35u_xxx (.39) | 82% ✗ | nan (blow-up or 5-min cap) | 11 terms | 78% ✗ | nan |

Bold = coefficient snapped to an exact rational by the posterior.

Videos and figures:
- `figures/heat_extrapolation.{mp4,gif,png}` and `figures/burgers_extrapolation.{mp4,gif,png}`. Top panel: truth, learned EML PDE, pysindy, and the noisy training data. Bottom panel: relative L2 error over time, with the train/extrapolate boundary marked.
- `figures/ode_newic.png`: every ODE from its new initial condition.

## Comparison with PDE-FIND (Rudy et al. 2017, arXiv 1609.06401v1, Table I)

| system | PDE-FIND reported error (clean, 1% noise) | our error (clean, 1% noise) | pysindy error (clean, 1% noise) |
|---|---|---|---|
| Burgers | 0.15% ± 0.06%, 0.8% ± 0.6% | 0.0027% (+2 terms ~1e-5), 1.7% (+2 small terms) | 0.0064%, 2.1% (correct structure both) |
| KdV | 1% ± 0.2%, 7% ± 5% | 0.023% (needs a low-pass \|k\| < 6), **fail** (wrong structure) | 1.4% (+4 small terms), **fail** |

- PDE-FIND's numbers are from their Table I, read from the arXiv PDF; their noise is also 1% of sd(u).
- Their table prints Burgers as "u_t + uu_x − u_xx = 0", but the dataset's viscosity is 0.1.
- The comparison is not apples to apples:
  - Our clean-data x-derivatives are spectral; theirs are finite differences.
  - We use a single noise draw; they report mean ± sd.
- **KdV, clean:** the raw data gives u_t = −5.14u·u_x − 0.71u_xxx under *any* time derivative (gradient, SG5, SG9).
  - Tiny dispersive radiation at k > 4 (ω = k³) is not resolved by dt = 0.1, and it dominates u_xxx.
  - Integrating the true equation reproduces the data, so the data is fine. The cutoff kc = 6 was chosen by looking at the data, which is tuning.
- **KdV, 1% noise** is a *selection* failure, not a derivative failure: LS on the true structure with the same SG features gives −5.82, −0.97 (3%).

## What this shows (honest)

1. **Wherever the equation is recovered, this is linear regression on derivative features, and EML adds nothing over SINDy in expressiveness.**
   - Heat, Burgers, KdV, damped oscillator, LV and Fisher are polynomial in (u, u_x, u_xx, u_xxx).
   - Pysindy gets the same coefficients on heat, the oscillator and decay, and it has the better Burgers-noisy structure.
2. **What the Bayesian layer does add:**
   - **Exact rational snapping, with posterior mass.** LV, Fisher-KPP, KdV and the oscillator's 4 come out as exact rationals, so the learned equation integrates to the true trajectory (LV new-IC error 1e-15; Fisher 4e-7).
     The free coefficients get sd's, e.g. heat D = 0.3673 ± 0.0020 (true 0.37).
   - **Sparser structures than STLSQ at a fixed threshold** on LV, Fisher and pendulum + Fourier. pysindy's threshold was not tuned per system; a tuned threshold would probably fix those.
3. **sin/cos.** With the Fourier unit the pendulum is recovered exactly (−9.807 sin θ, 0.14% new-IC error).
   - Without it, the best fit is a cubic (−9.46θ + 1.27θ³). It fits the training swing, but the larger new swing is 109% wrong (pysindy with polynomials: 103%).
   - The unit is just SINDy's Fourier library expressed as a complex-weight EML node.
4. **EML-specific failure modes:**
   - The tree grammar contains near-aliases of simple terms: ln x, ln(e − ln x) and ln(eˣ − ln x) ≈ x on the data, and e^z − 1 ≈ z.
   - Its bit-length prior ranks these with or above the polynomial truth. Logistic fails in both forms (pysindy gets it) even though the predictions are fine (1–2%).
   - Adding the leaves and dropping the negative powers fixed the cases above; the logistic aliases remain.
5. **Log form:**
   - Lotka-Volterra is linear in it (d ln x/dt = ⅔ − 4⁄3·y), but the identity form also worked, because x·y is a monomial unit.
   - It hurts Fisher-KPP, where u → 0 ahead of the fronts.
   - Logistic fails in either form.
   - Use it only for states bounded away from 0.
6. **Fragility:**
   - Derivative windows, the thinning stride and the KdV low-pass were tuned on these data.
   - In an earlier noise draw, Fisher-KPP picked the e^{u_xx} alias.
   - Before the thinning was added, the heat equation picked 6 terms.
   - One seed is not a benchmark. Next step: several seeds and noise levels, and the joint-evidence fix rerun on the wide benchmark.
