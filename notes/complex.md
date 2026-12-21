# Complex weights for EML units (`complex_eml.py`, `bench_complex.py`)

**Question.** Do imaginary numbers make the hard targets shallow? These targets need depth 8–48 in the 1-only grammar (`notes/depth_table.md`): sin, cos, damped oscillations, √(x²+y²), atan2, e^{−x²} and 1/√(1−v²).

**Answer.**
- With complex affine node inputs they need depth 1–2 (depth 3 for Hill). The identities are proved in Lean.
- At N = 200, a library of depth ≤ 2 complex units recovers **86/96** runs, against 30/96 for the real-only wide library.
- The cost is a 3–5× larger library, and complex units add a new kind of spurious near-fit: atan-shaped logs fit sigmoids.

## Model
E[y] = linkinv(a + Re Σ_k b_k T_k(x)), with link ∈ {id, log} and |S| ≤ 3 units. The inputs of every node are complex affine combinations.

| unit | EML form | depth | what it gives |
|---|---|---|---|
| X | x_j | 0 | linear terms |
| E | eml(w·x, 1) = e^{w·x} | 1 | w = −γ + iω: A e^{−γt} cos(ωt + φ) through a complex b |
| L | e − eml(1, x_a + w x_b + c₀) = ln(·) | 1 | ln(x + iy): Re is ln√(x²+y²), Im is atan2. ln(x + K): MM. ln(1 ± v): Lorentz |
| P | eml(c·ln x, 1) = x^c | 2 | the Gaussian under the log link |
| S, C | ln(e^{wx} ∓ e^{−wx}) | 2 | w = i gives ln(2i sin x): Snell and projectile under the log link |
| H | ln(xⁿ + K) | 3 | Hill under the log link |

- **Grid.** The weights come from a Gaussian-rational grid: real parts in {0, ±¼, ±½, ±1, ±2} and imaginary parts in {0, ±½, ±1, ±3/2, ±2, ±3} for E. L, S, C and H have smaller lists (see `units()`).
- **Dedup.** Units are deduplicated by the real span of {Re T, Im T} at 24 fingerprint points, keeping the cheapest unit in each class.
- **Output variants.** A complex unit enters in three forms: b complex (2 columns, Re T and −Im T), b real (Re T only), or b imaginary (Im T only).
- **Search.** A weighted-LS screen at grid weights scores all singles. It then extends the top 40 singles by every unit, and extends the top 40 pairs, plus the best 3 pairs through each top single, by every unit. Two passes of 1-swap local search follow.
- **Scoring.** The best 15 sets and all their subsets are scored exactly. Each unit is tried with its grid weights snapped or freed, and freed weights (γ, ω, K, n) are refined with `scipy.optimize.least_squares` (LM) together with a and b.
- **Score.** Profiled Gaussian log-likelihood − bits·ln 2 − ½ ln N per real parameter. A complex b counts as 2 parameters and a freed weight part as 1.

## The prior is an extra layer, not Solomonoff over {1, eml}
Complex weights are an extra prior layer on top of the 1-only grammar. A weight such as i or ½ is a single symbol here, but a deep tree in the 1-only grammar (i is depth 21, 2 is depth 8). The bits below are therefore a design choice and not derived from the 1-only grammar. The 1-only grammar remains the reference prior in `notes/depth_table.md`.

| weight | bits |
|---|---|
| 0 (absent) | 0 |
| ±1 | 1 |
| ±2, ±½ | 3 |
| ±3/2, ±3, ±¼ | 5 |
| ±i | 3 (= 2 for using i + 1) |
| ±1 ± i | 4 |
| ±2i, ±i/2 | 5 |
| ±3i/2, ±3i | 7 |
| ½ + 2i | 8 |
| freed real part (γ, K, n) | ½·log₂N = 3.8 at N = 200 (BIC/MDL approximation, not a prefix code) |
| freed imaginary part (ω) | 2 + 3.8 |

**Structure costs.**
- **Per unit:** log₂ 7 = 2.8 bits for the kind, plus log₂ max(p, 2) per variable, plus log₂ 3 = 1.6 bits for the output form of a complex unit.
- **Output coefficients and intercept:** ½ ln N nats per real parameter.

**Deferred future work.** One prefix-code rule for every constant (weights, leaves and coefficients). Each constant would take the cheapest of three descriptions:
- an exact rational p/q (Elias-style code, q ≤ 12);
- a named constant (e, π, i), at about 3 bits;
- a float with a fixed mantissa code, so that the prior is a proper Solomonoff-style prior.

That rule would come with a numerical Kraft check, Σ 2^(−bits) ≤ 1. It is **not** implemented. The ½·log₂N float cost used here is the BIC approximation and is data-dependent.

## Results (N = 200, additive noise with sd = 1% or 5% of sd(f), 3 seeds per level, 96 runs per method)
**Exact** means the selected structure, with its free constants refit to the noiseless target on 2,000 fresh points, has max relative error < 1e-6. In addition, no output term and no freed weight may refit to ≈ 0.
- **fit err** is the relative RMS of the noisy-data fit against the noiseless target at the fresh points (median over 6 runs).
- **Depth** is the 1-only depth from `notes/depth_table.md` against the depth with complex weights.
- **Real-only** is `wide_eml` (pure-EML trees of depth ≤ 3 for p = 1 and ≤ 2 for p ≥ 2, plus real weighted monomial units).
- **SINDy** is pysindy's poly(3) + Fourier(1, 2) library with STLSQ. The threshold is picked by BIC over 21 values, on y and on log y.
- **gplearn** uses {+, −, ×, ÷, √, log, sin, cos}, its defaults and a constant refit.

| target | real-only: exact (1%/5%) · fit err | complex: exact · fit err | depth 1-only → complex | SINDy | gplearn |
|---|---|---|---|---|---|
| sin x | 0/0 · 0.16 | **3/3** · 0.0022 | 42 → 1 | 3/3 · 0.0006 | 3/3 · 0 |
| cos x | 0/0 · 0.032 | **3/3** · 0.0027 | 48 → 1 | 3/3 · 0.0014 | 3/3 · 0 |
| 2.5 cos(1.5t + 0.7) | 0/0 · 1.0 | **3/3** · 0.0021 | – → 1 | 0/0 · 0.25 | 0/0 · 0.15 |
| e^{−0.3t} cos(2t + 0.5) | 0/0 · 1.1 | **3/3** · 0.0036 | – → 1 | 0/0 · 0.50 | 0/0 · 0.79 |
| √(x²+y²) | 0/0 · 0.049 | **3/3** · 0.0021 | 24 → 1 (log link) | 0/0 · 0.039 | 1/1 · 0.22 |
| x²+y² | 3/3 · 0.0013 | 3/3 · 0.0028 | 12 → 1 (log link) | 0/0 · 0.0038 | 3/3 · 0 |
| atan2(y, x) | 0/0 · 0.049 | **3/3** · 0.0018 | – → 1 | 0/0 · 0.10 | 0/0 · 0.23 |
| e^{−x²/2}, x ∈ [−3, 3] | 3/3 · 0.0020 | 3/3 · 0.0021 | 11 → 2 (log link) | 2/0 · 0.008 | 0/0 · 0.22 |
| 1/√(1−v²) | 0/0 · 0.012 | **3/2** · 0.0031 | 20 → 1 (log link, width 2) | 0/0 · 0.013 | 0/0 · 0.035 |
| sin θ₁/sin θ₂ | 0/0 · 0.0039 | **3/3** · 0.0025 | – → 2 | 0/0 · 0.009 | 1/1 · 0.054 |
| 2π√(L/g) | 3/3 · 0.0014 | 3/2 · 0.0023 | log link 1 → 1 | 0/0 · 0.007 | 0/0 · 0.16 |
| v² sin(2θ)/g | 0/0 · 0.022 | **2/1** · 0.0069 | – → 2 | 0/0 · 0.062 | 0/0 · 0.50 |
| MM 2x/(0.5 + x) | 0/0 · 0.0051 | **3/2** · 0.0026 | 10 → 1 (log link, width 2) | 0/0 · 0.010 | 0/0 · 0.23 |
| Hill 2x²/(2.25 + x²) | 0/0 · 0.0044 | **3/0** · 0.0044 | 14 → 3 | 0/0 · 0.005 | 0/0 · 0.11 |
| x² (check) | 3/3 · 0.0019 | 3/3 · 0.0027 | log link 1 → 1 | 0/0 · 0.003 | 3/3 · 0 |
| gravity 6.674 m₁m₂/r² (check) | 3/3 · 0.0011 | 2/3 · 0.0024 | log link 1 → 1 | 0/0 · 0.048 | 0/0 · 0.092 |
| **total exact** | **30/96** | **86/96** | | **14/96** | **28/96** |
| median s/run | 5.9 (the 18 runs of sin, cos and A cos ran under CPU contention: 26–51 s) | 7.4 | | 0.2 | 11.4 |

`python bench_complex.py table` regenerates the counts. Raw results are in `results/complex_{complex,real,sindy,gplearn}.jsonl`, which keep the top formulas.

**Coefficients** (seed 0, from the top formula, ± 1 sd):
- **Damped oscillator:** γ = 0.3000 ± 0.0004, ω = 2.0000 ± 0.0004, b = 0.8774 + 0.4782i, so A = 0.999 and φ = 0.499 (1%). At 5%: γ = 0.2999 ± 0.0022, ω = 2.001 ± 0.002.
- **2.5 cos(1.5t + 0.7):** ω = 1.5000 ± 0.0002, |b| = 2.501 and arg b = 0.698.
- **√(x²+y²), x²+y² and atan2:** coefficient 1.001 / 2.002 / −1.001i on ln(x + iy).
- **Lorentz:** −0.499 and −0.500 on ln(1 + v) and ln(v − 1).
- **Gaussian:** −0.4999 ± 0.0007 on x².
- **Pendulum:** ½ and −½.

Figure: `figures/complex_fits.png` (5% noise, seed 0; projectile is a miss there, see below).

## What is new, and what is not
- **Not new:** frequency and damping as one complex exponent. That is Prony's method, matrix pencil and DMD, and SINDy with a Fourier library does the same for integer frequencies. Here the only additions are the selection posterior and the EML framing.
- **The useful part:** one complex log unit, ln(x + iy), gives |z|, x²+y² and atan2 at depth 1, and the same unit family gives the Lorentz factor, MM, Snell and the projectile range under the log link.
  - None of the three baselines recovers √(x²+y²), atan2, Lorentz, Snell (except gplearn 2/6), MM or Hill.
  - gplearn and SINDy recover sin and cos because sin and cos are their primitives. Neither recovers a non-integer frequency or a damped oscillation.
- **Real weights alone do the Gaussian, x², gravity and the pendulum.** The real-only library is as good or better there. Complex weights are not needed for power laws.

## Cost, honestly
1. **Library growth.** For p = 1 there are 146 grid units, and 106 of them have an imaginary weight. With the three output variants and dedup that gives 209–216 columns, against about 37 without the imaginary weights. For p = 3 there are 785–809 columns.
   - The real-only wide library has 107 columns (p = 1, D = 3), 131 (p = 2) and 1,509 (p = 3).
   - Exact scoring is the main cost: each set is fit 2^|S| times (each unit snapped or freed).
2. **Search, not the posterior, caused the first projectile failures.** The first version's screen was crowded out by flexible 2-column complex units: (ln x₃ + w·x₁)-type units filled the top-40 pairs, so the true triple was never proposed.
   - Adding the "best pairs through each top single" step and 1-swap local search fixed the projectile at 1% for seeds 0 and 1 (seed 0: the true set scores 946.3, against the earlier top of 936.3). Seed 2 still frees the shift, giving ln(g − 0.26 ± 0.09).
   - Gravity at 1% (seed 0) is still a search failure. The true set scores 277.7, but the top found is a complex 2-variable pair at 256.9 that holds 0.91 of the mass.
3. **Spurious near-fits from complex weights (posterior failures, 5% noise):**
   - **Hill, 3 of 3 misses.** Re[i·ln(x − a + ib)] = arctan-type sigmoid, and ln(2 sinh(x/2)) − x fits Hill's sigmoid within the noise. The true L + H set scores 741.2 against a winner at 742.4 (seed 1). Hill is recovered 3/3 at 1%.
   - **Projectile, 2 misses at 5%.** ln(g − 1) with coefficient −0.88 replaces ln g on g ∈ [5, 15] (624.4 for the true set against 626.0). The pendulum miss at 5% is the same ln(g − 1) pattern. The MM and Lorentz misses at 5% are real-valued near-fits: x^{−0.2} with ln x, and e^{−v} in place of ln(1 + v).
   - **Extra imaginary part.** In 4 of 96 runs (√ and x²+y², seed 0, both noise levels, all from one noise draw), the top b is complex with an imaginary part at 2.7 sd. That adds a superfluous atan2 term. It still counts as exact, because the imaginary part refits to 0.
   - **Size of the charge.** The imaginary part costs log₂ 3 bits plus ½ ln N nats. That beats chance gains of about 3 nats only part of the time, so the penalty matters exactly when the noise is large compared with the gap between a sigmoid and a complex log.
4. **The branch cut is an asset and a risk.**
   - Asset: Lean's `gauss_depth2` holds for all x ≠ 0, because exp(2 log x) cancels the iπ.
   - Risk: ln(x + iy) gives atan2 only for x > 0, which is the box used here. For x < 0 the principal branch jumps at y = 0.
5. **None of this is Solomonoff over 1/eml.** The depth gains come from the weights, which are priced by the table above and not by tree size. Under the 1-only prior, i alone costs 21 levels.

## Leaves {1, x, i, c} without weights (coordinator scope addition)
See `notes/depth_table.md`, last section.
- **The leaf i brings sin and cos to depth 9** for any ω > 0 (Lean `TC.sin_leafI`, `TC.cos_leafI`). The damped oscillator takes 10, √(x²+y²) and atan2 take 11, Lorentz 5 under the log link, and MM 6 (constructions).
- **Exhaustive scan.** `depth_leafi.py` finds no target exact at depth ≤ 3 with the leaves {1, x, i}.
- **Consequence.** A regression library of depth ≤ 3 trees over {1, x, i} cannot represent any of the missed targets.
  We therefore re-ran sin, cos, the damped oscillator, the Gaussian, MM, Hill, √(x²+y²) and the relativistic factor with the weighted grammar above, which contains the leaf grammar's i and c as weights.
  - In that grammar a free float constant costs ½·log₂N bits and i costs a fixed 2 bits.
  - The results are the rows above.

## Lean
`lean/EmlProofs/ComplexWeights.lean`: 0 sorry, and the axioms are only `propext`, `Classical.choice` and `Quot.sound`.
- `damped_re`, `damped_phase`, `cos_depth1`, `sin_depth1`
- `norm_re`, `norm_loglink`, `sumSq_loglink`, `atan2_im` (x > 0)
- `pow_depth2`, `gauss_depth2` (x ≠ 0), `lorentz_loglink` (|v| < 1)
- `TC.depth_expIω` (= 9 by `rfl`), `TC.cos_leafI`, `TC.sin_leafI`
