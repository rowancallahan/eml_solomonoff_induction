# Classic physics + biology benchmark, macro grammar, and "Solomonoff pruning" (`macro_eml.py`, `bench_classic.py`)

Run: `python macro_eml.py redundancy`, `python macro_eml.py table`, `python bench_classic.py {wide,macro,sindy,sindy_pi,gplearn}`,
`python bench_classic.py table`, `python bench_classic.py plot`.
Results: `results/classic_{macro,wide,sindy,sindy_pi,gplearn,macro_notrig,redundancy}.jsonl`.
Figures: `figures/classic_recovery.png`, `figures/classic_examples.png`.

## Summary (Part 3 benchmark: 40 equations x 2 noise levels x 3 seeds = 240 runs per method)
| method | exact recoveries | median s/run (1 core, machine shared) |
|---|---|---|
| **macro grammar** (`macro_eml.py`) | **211 / 240** (35 of 40 equations 6/6) | 31 |
| wide EML, pure-EML library + weighted monomial units (`wide_eml.py`, existing) | 125 / 240 | 4 |
| SINDy, STLSQ on polynomial(3) + {sin, cos, exp, log, 1/x}, threshold by BIC | 46 / 240 | 0.1 |
| SINDy-PI (pysindy `SINDyPI`, cvxpy L1), implicit library [Θ(x), y·Θ(x)], Θ = polynomial(2) | 32 / 240 | 0.2 |
| gplearn (pop. 1000, 20 gens, {+, −, ×, ÷, √, log, sin, cos, inv, exp}) | 31 / 240 | 6 |

- **Data:** N = 300 uniform in the box, y = f + N(0, (lvl·rms f)²), lvl ∈ {1 %, 5 %} (homoscedastic, so the Gaussian likelihood
  is correctly specified and coverage means something). Recovery = top formula, free constants refit to the noiseless f on 2,000 fresh
  points (snapped rationals fixed), max error < 1e-6·max|f|, no refit term ~ 0. Same check for every method (SINDy/gplearn: every float refit).
- **Coefficients** (top structure, snaps released, recovered runs only): Laplace (Gauss–Newton = Gaussian conjugate posterior for the
  identity link) when there is no inner constant, else **NumPyro NUTS** (500 warmup + 1,000 draws, N(0, 10³(1+|θ̂|)) priors). SVI was not needed.
  "True" coefficients = the same structure refit to the noiseless target.
  - 90 % interval coverage: **Laplace 0.91** (393 coefficients), **NUTS 0.99** (157; intervals too wide, likely the near-flat priors
    on weakly identified inner constants, e.g. MM's c1 ∈ [1.6, 2.8] at 5 %). By noise: 0.93 at 1 % and 0.93 at 5 %.
  - Median max-relative coefficient error per run: 0.14 % at 1 % noise, 0.65 % at 5 % (params whose true value is 0 excluded).
  - 156 of the 339 non-intercept constants in recovered formulas were snapped to rationals (e.g. Hill n=2 → b = −1 and c = 1,
    projectile → exponents 1 and −1); the rest stay floats (allometric 0.75: free 0.749 beats rat_bits(3/4) = 9 bits; G, 9.81, 0.0862 always floats).

**What still fails (macro, 29/240):**
| equation | macro | why |
|---|---|---|
| relativistic m0/√(1−v²/c²) | 0/6 | **posterior**: at 1 % the true structure (exp(a + ln m0 + ln c − ½ ln(c²−v²)), score 1125.4 unsnapped) loses to the cheaper approximant m0·(cos(v/c) − 0.55)^−0.45 (1130.7); at 5 % to m0·exp(0.94 (v/c)³). The data (v/c ≤ 0.9) do not pin the singularity. |
| Planck ν³/(e^{ν/T} − 1) | 0/6 | **search**: needs ln(exp(ν/T) + c) with c = −1, an offset near the edge of positivity; finds Wien-like ν² e^{−ν/T}(ν + 1.5T)-type approximants. |
| competitive inhibition V S/(Km(1 + I/Ki) + S) | 0/6 | **search**: needs ln(S + c₁ I + c₂) (2 inner constants); found 3–4-term approximants. SINDy-PI gets 3/6 here. |
| Bateman 5(e^{−0.2t} − e^{−1.5t}) | 0/6 | **search**: needs two exp(c t) columns with different c; it was recovered in one development run (seed 0, 1 %) with a larger beam (top = 40) and an earlier pruning rule; the final settings (beam 30, for speed) miss it. |
| Haldane V S/(Km + S + S²/Ki) | 2/6 | search/posterior: the recovered form is the factorization exp(a − ln(c₁S + 1/S + c₂)); at 5 % a one-factor MM-like approximant wins. |
| logistic | 5/6 | one 5 % run picked a cheaper 1-constant form. |

**Pure-EML wide library (125/240) misses** everything with a sum or constant inside a nonlinearity (Doppler c − v, √(x²+y²), MM, Hill,
Monod, logistic, Gompertz, Nernst), and all trig (sin, cos, Snell, projectile). On the wide allometric box M ∈ [0.5, 50] its depth-3
library has only 20 finite trees (overflow, cf. Part 1), but it still gets M^0.75 through the log link.
SINDy's failures are structural: no power laws with non-integer or negative exponents in its library, no products of a monomial with
1/r², no constants inside nonlinearities; its successes are exactly the polynomial / additive laws (KE, mgh, spring, Lorentz, x²+y², sin x,
Lineweaver–Burk, Henderson–Hasselbalch). SINDy-PI represents rationals y = Θξ/(1 − Θη) and gets MM, Monod, Hill-2 (6/6), Haldane 4/6,
competitive 3/6; it cannot represent Hill-3 (degree 3), power laws, exp, trig. Its "recoveries" are lenient: e.g. MM comes out as a
degree-2/degree-2 rational with a near-common factor that the constant refit removes.

**Does the macro grammar break what worked?** No: every equation the pure library recovers, the macro grammar recovers at least as
often (Q10: 5 → 6). Cost: ~8× slower (31 s vs 4 s median).

**Imaginary unit instead of trig (ablation, `results/classic_macro_notrig.jsonl`, sin/cos removed, i kept):** sin x 5/6
(−Re(i·e^{ix})), oscillator 6/6 (A·Re e^{1.5it}), damped 6/6 (e^{−0.3t}·Re e^{2it}), projectile 3/6
(Re ln(1 − e^{4iθ}) = ln(2 sin 2θ): the complex log does the work), Snell 0/6 (needs ln sin θ for two variables: two complex
constants, over the column budget). So i plus a real frequency constant replaces sin/cos for linear-in-trig laws, at some loss
when the trig sits inside a log.

### Per equation (recovered / 6; macro coefficient error, coverage, s/run)
| equation | wide | macro | sindy | sindy_pi | gplearn | macro coef. rel. err (median) | macro 90% coverage | posterior | macro s/run |
|---|---|---|---|---|---|---|---|---|---|
| gravity G m1 m2/r^2 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0043 | 1.00 (18) | laplace | 65 |
| Coulomb q1 q2/(4 pi eps r^2) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0062 | 0.78 (18) | laplace | 72 |
| kinetic m v^2/2 | 6/6 | 6/6 | 6/6 | 0/6 | 3/6 | 0.0031 | 0.67 (12) | laplace | 30 |
| potential m g h | 6/6 | 6/6 | 6/6 | 3/6 | 0/6 | 0.0008 | 0.83 (12) | laplace | 31 |
| grav. potential G M m/r | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0011 | 1.00 (12) | laplace | 37 |
| Kepler T = 2pi sqrt(a^3/(G M)) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.003 | 0.67 (12) | laplace | 32 |
| pendulum 2pi sqrt(L/g) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0039 | 0.83 (12) | laplace | 29 |
| ideal gas n R T/V | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0011 | 1.00 (12) | laplace | 29 |
| Snell n2 = n1 sin t1/sin t2 | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0051 | 0.94 (18) | laplace | 40 |
| relativistic m0/sqrt(1-v^2/c^2) | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | – | – | – | 47 |
| Gaussian exp(-x^2/2) | 6/6 | 6/6 | 0/6 | 0/6 | 5/6 | 0.0014 | 1.00 (12) | laplace | 14 |
| I.6.2 normal(th; sig) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0041 | 0.89 (18) | laplace | 68 |
| Doppler f0 c/(c - v) | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0033 | 1.00 (18) | laplace | 36 |
| centripetal m v^2/r | 6/6 | 6/6 | 0/6 | 0/6 | 6/6 | 0.0023 | 1.00 (18) | laplace | 39 |
| spring k x^2/2 | 6/6 | 6/6 | 6/6 | 0/6 | 4/6 | 0.0037 | 0.67 (12) | laplace | 23 |
| projectile v^2 sin(2 th)/g | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0064 | 0.83 (18) | laplace | 44 |
| Stefan-Boltzmann 5.67 A T^4 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0042 | 0.78 (18) | laplace | 32 |
| Lorentz q (E + v B) | 6/6 | 6/6 | 6/6 | 0/6 | 3/6 | 0.0059 | 1.00 (18) | laplace | 51 |
| sin x | 0/6 | 6/6 | 6/6 | 0/6 | 6/6 | 0.00056 | 1.00 (12) | laplace | 11 |
| oscillator A cos(1.5 t) | 0/6 | 6/6 | 0/6 | 0/6 | 2/6 | 0.00046 | 0.94 (18) | nuts | 66 |
| damped exp(-0.3 t) cos(2 t) | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.00069 | 1.00 (24) | nuts | 57 |
| x^2 + y^2 | 6/6 | 6/6 | 5/6 | 3/6 | 0/6 | 0.0012 | 0.83 (12) | laplace | 25 |
| distance sqrt(x^2 + y^2) | 0/6 | 6/6 | 0/6 | 0/6 | 2/6 | 0.0034 | 0.83 (12) | laplace | 25 |
| Planck nu^3/(exp(nu/T) - 1) | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | – | – | – | 58 |
| Michaelis-Menten 2 S/(0.5 + S) | 0/6 | 6/6 | 0/6 | 6/6 | 0/6 | 0.0092 | 1.00 (18) | nuts | 17 |
| Hill n=2 1.5 S^2/(1 + S^2) | 0/6 | 6/6 | 0/6 | 6/6 | 0/6 | 0.01 | 1.00 (18) | laplace/nuts | 16 |
| Hill n=3 S^3/(1.2^3 + S^3) | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0091 | 1.00 (18) | nuts | 19 |
| Monod 0.8 S/(2 + S) | 0/6 | 6/6 | 0/6 | 6/6 | 0/6 | 0.0072 | 1.00 (18) | nuts | 13 |
| logistic 10/(1 + 9 exp(-0.8 t)) | 0/6 | 5/6 | 0/6 | 0/6 | 0/6 | 0.078 | 1.00 (20) | nuts | 24 |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0027 | 1.00 (18) | nuts | 27 |
| allometric 3.4 M^0.75 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.003 | 1.00 (12) | laplace | 14 |
| Arrhenius 5 exp(-4/T) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0013 | 1.00 (12) | laplace | 16 |
| Q10 2 * 2.3^((T-20)/10) | 5/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0034 | 1.00 (12) | laplace | 16 |
| half-life N0 2^(-t/tau) | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.0035 | 0.89 (18) | laplace | 68 |
| competitive inhib. 2 S/(0.5(1 + I/0.3) + S) | 0/6 | 0/6 | 0/6 | 3/6 | 0/6 | – | – | – | 46 |
| Lineweaver-Burk 1/v = 0.25/S + 0.5 | 6/6 | 6/6 | 6/6 | 1/6 | 0/6 | 0.0016 | 1.00 (12) | laplace | 18 |
| Haldane 2 S/(0.5 + S + S^2/3) | 0/6 | 2/6 | 0/6 | 4/6 | 0/6 | 0.045 | 1.00 (8) | nuts | 25 |
| Henderson-Hasselbalch 4.76 + log10(A/HA) | 6/6 | 6/6 | 5/6 | 0/6 | 0/6 | 0.0076 | 1.00 (12) | laplace | 27 |
| Nernst 0.0862 T ln(Co/Ci) | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0.016 | 1.00 (18) | laplace | 34 |
| Bateman 5(exp(-0.2 t) - exp(-1.5 t)) | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | – | – | – | 37 |



## Part 1: do we need "Solomonoff pruning"? (`results/classic_redundancy.jsonl`)
All trees of depth ≤ d over leaves {1, x} (d ≤ 4) and {1, x, y} (d ≤ 3), evaluated at 8 transcendental points in complex arithmetic
(principal log). "Distinct" = distinct exact function (key: complex log of the value, rounded to 8 or 11 digits; the range is the
rounding sensitivity). "Affine" = distinct up to a + b·T, the quotient the posterior already uses. "Overflow" = not finite at some point.

| vars, depth | trees | finite | distinct functions | distinct up to a + b·T | trees / distinct | finite / distinct | finite / affine-distinct |
|---|---|---|---|---|---|---|---|
| 1, d ≤ 2 | 38 | 38 | 38 | 25 | 1.00 | 1.00 | 1.52 |
| 1, d ≤ 3 | 1,446 | 990 | 987–988 | 743–807 | 1.46 | 1.00 | 1.23–1.33 |
| 1, d ≤ 4 | 2,090,918 | 302,330 | 262,921–291,847 | 218,517–259,447 | 7.2–8.0 | 1.04–1.15 | 1.17–1.38 |
| 2, d ≤ 2 | 147 | 147 | 147 | 121 | 1.00 | 1.00 | 1.21 |
| 2, d ≤ 3 | 21,612 | 11,028 | 11,012–11,022 | 10,092–10,424 | 1.96 | 1.00 | 1.06–1.09 |

What this says:
1. **Function-level redundancy is small.** Among trees that are finite on the domain, distinct functions are 87–100 % of trees
   (ratio 1.00–1.15). Quotienting by a + b·T adds another 1.1–1.4×. True duplicates exist from depth 3 on (e.g. eml(1, eml(eml(1,1),1))
   = 0 = eml(x, eml(eml(x,1),1))); the README's "no duplicates up to depth 3" was a too-coarse check.
2. **The big redundancy is overflow, not equivalence.** 86 % of depth-4 trees (and 49 % of 2-variable depth-3 trees) overflow on
   x ∈ [0.41, 2.24] (towers like exp(exp(eˣ))). Dropping them is "domain pruning", and it is where the factor 7–8 comes from.
3. **Does it buy a level?** Depth d+1 is (children)². Exact dedupe of children is lossless (eml(A,B) depends only on the values of A, B);
   affine dedupe of children is *not* (a + b·A inside exp changes the function), so it only applies at the output.
   - Unpruned depth 5 (1 var): 2.09M² = 4.4·10¹². Pruned to finite + distinct children: (2.6–2.9·10⁵)² = 6.9–8.5·10¹⁰, **50–60× smaller**,
     of which ~1.3× is the function quotient and the rest is overflow pruning.
   - At the atlas scan rate (2.09M trees in 1.3 s, separable GEMM trick, 1 core) that is ~12 CPU-hours per target pruned vs ~1 CPU-month
     unpruned. So pruning moves an exhaustive single-tree depth-5 scan from infeasible to "one GPU-hour per target", but not to
     "interactive on our 4 cores". Not run here.
   - 2 variables: depth 4 = 467M trees (already scanned in the atlas); pruned children give 1.2·10⁸ (3.9×).
4. **Verdict.** The function quotient is already in the scoring (posterior mass is summed per function), and quotienting the *search*
   space by function buys only 1.04–1.4×: not needed. Domain-validity pruning of children (drop trees that overflow or go complex on the
   input box) is worth 7–8× per level at depth 4 and ~50× at depth 5, and is what you would implement if you want depth 5. It is
   domain-dependent: a wide input box (allometric M ∈ [0.5, 50]) leaves only 20 finite depth-≤3 trees, see below.
   Even depth 5 does not reach sin, x·y or x² exactly (`notes/depth_table.md`: 8–48 levels). Depth is the wrong axis for these targets;
   that is what the macro layer is for.

## Part 2: the macro grammar (a separate, documented prior layer)
**What it is.** Named macros, each with a pure-EML expansion (templates from `notes/lean_table.md`, checked numerically at import;
sin/cos use the Lean-certified sizes). The **Solomonoff prior over pure EML programs stays the reference**: under it a formula costs the
bits of its expansion. The macro prior is a **deliberate re-weighting toward symbols we care about**: each macro costs a chosen
description length, far below its expansion. Learnable real constants c are *not* EML terms; they are parameters (BIC: ½ ln N each),
or rationals when snapped (wide_eml's `rat_bits`). With them, inner constants stop costing 6–8 levels (`notes/depth_table.md`, column 4).

| macro | EML K (RPN length) | EML depth | Solomonoff bits of expansion (1 var) | chosen bits | why |
|---|---|---|---|---|---|
| add | 27 | 8 | 41 | 2 | arithmetic: most frequent in physics laws |
| mul | 17 | 8 | 26 | 2 | same |
| sub | 11 | 4 | 17 | 2.5 | |
| div | 17 | 6 | 26 | 2.5 | |
| sq | 17 | 8 | 26 | 2.5 | small powers (any power law is already free under the log link) |
| inv | 17 | 6 | 26 | 3 | |
| sqrt | 51 | 15 | 77 | 3 | |
| cube | 33 | 16 | 50 | 4 | needed for Hill n = 3 |
| exp | 3 | 1 | 5 | 3 | elementary transcendentals |
| ln | 7 | 3 | 11 | 3 | |
| sin | 367 | 42 | 551 | 3.5 | trig: half a bit dearer than exp |
| cos | 285 | 48 | 428 | 3.5 | |
| neg | 17 | 6 | 26 | 4 | rarely needed: the sign of b absorbs it |
| leaf x_j | – | 0 | – | 1 + log2 p | |
| scaled leaf c·x_j | – | – | – | leaf + 2 | (+ ½ ln N for c) |
| i (imaginary unit) | 83 | 21 | – | 3 | named constant leaf; only in exp(i c x) and i·exp(i c x) |
| column wrapper G / ln G / ln(G + c) | – | +0 / +3 / – | – | 0 / 1 / 3 | |

**Search.** Columns `G | ln G | ln(G + c)`, G a macro expression of depth ≤ 2 (level 1: unary(leaf), binary(leaf, leaf);
level 2: unary(level 1), binary(unary-level-1, unary-level-1), binary(leaf, level 1)), at most 2 constants per column, inside the
existing width layer and links: E[y] = linkinv(a + Σ b_k col_k). Counting the column wrapper and the exp link, the deepest formulas
are macro depth 4 (e.g. exp(a + b·ln(sub(sq c, sq v)))).
- Library: p = 1 / 2 / 3 / 4 → ~7k / 51k / 85k / 154k columns (constant-bearing expressions enter at a grid of constant values;
  cap 48 grid points per column for p ≤ 2, 16 for p ≥ 3), deduped per kind by affine fingerprint.
- Screen: the K × K pair + beam screen of wide_eml on the 1,000 columns with the best |corr| to the working response or to residuals
  after the 20 best / 30 cheapest single columns (≤ 4 grid variants per expression).
- Exact stage: the 30 best distinct structures (2 grid inits each) + the 15 best singles and pairs, all subsets,
  joint Levenberg–Marquardt on the y scale for a, b and every inner constant; rational snapping of b and c (q ≤ 4) for the best 6.
  Score = profile log-lik − (#free/2) ln N − ln 2·(rational bits) + log prior (2^-bits per column, width ~ Poisson(1)).
- Links: id, then log with the id fit as IRLS pilot, then log again with the best log fit as pilot. Working-space floor 1e-6·max|y|
  (wide_eml uses 2 %, which clips targets that approach 0 and let wrong formulas fit the floor: Hill n = 3 failed until this was changed).

**Constants (current rule, kept).** Inner constants and b's are free floats (½ ln N nats each) unless snapping to a rational with
q ≤ 4 within max(4 se, 2 %) scores higher (cost wide_eml `rat_bits` = 1 + 2 log2(|p|+1) + 2 log2 q bits). The JSON records which
constants were snapped (`snapped`), e.g. Hill n = 2 → c = 1 (rational) and b = −1 (rational), G in gravity → float (intercept is never snapped).

**Future work (deferred by the user): one prior rule for all constants.** Each constant takes the cheapest of (i) an exact rational
p/q, log2|p| + log2 q + 2·log2 log2 bits (Elias-style), max denominator knob (default q ≤ 12); (ii) a named constant (e, π, i) at ~3 bits;
(iii) a free float at ½·log2 N bits; scored as fit + bits, with the chosen description reported per constant. This would make the
constant prior a proper code length again (Solomonoff-style), with "how complex a number we allow" as one knob.

## Part 4: what is new vs the literature
Sources: `notes/literature.md` and `notes/nn_parallel.md` §5 only; "?" = not stated there, not checked.

| feature | us (wide EML + macros) | VaSST | BSR / Bayesian Machine Scientist | PySR | SINDy / Bayesian SINDy | EML paper | EML-CD | universal-approx. paper |
|---|---|---|---|---|---|---|---|---|
| one complete operator (EML) as the reference grammar | yes | no | no | no | no | yes | yes | yes |
| explicit prior over formulas | yes: 2^-bits (Solomonoff reference + macro re-weighting) | yes: depth-decaying expansion, Dirichlet ops | BSR tree prior; BMS corpus-learned description length | no (parsimony) | spike-and-slab / horseshoe on library terms | no | no | no |
| posterior over formulas | exact scoring of enumerated sets, normalized; mass summed per function | mean-field VI, sample-and-rank | RJ-MCMC / parallel-tempering MCMC | no (Pareto front) | inclusion probabilities | no | no (Bayesian = future work) | no |
| sum of terms (width) | sparse linear layer, ≤ 4 terms | linear head over K = 3 trees | BSR: K trees + OLS; BMS: one expression | one expression | yes (library) | one tree | additive, one tree per edge | one deep tree |
| learnable constants inside nonlinearities | yes (NLS, ≤ 2 per column) | ? | ? | yes (known; not in notes) | no (linear coefficients; SINDy-PI: rationals) | no | affine leaves | yes (parametric atom) |
| coefficient intervals | Laplace / NUTS, coverage measured | NIG posterior of the head | BSR posterior samples; BMS ? | no | Bayesian SINDy: MCMC | no | no | no |
| rational snapping with a bit cost | yes | ? | ? | no | no | snap to discrete tree | no | no |
| log / GLM link | log link (+ GLM families in model.py) | ? | ? | ? | no | no | no | no |
| machine-checked identities (Lean) | yes (`lean/`) | no | no | no | no | no | no | no |
| exhaustive depth atlas + pruning count | yes (depth 4; Part 1) | no | no | no | no | no | no | no |

What is actually new, honestly: the combination (one complete operator as the reference program space + an explicit, documented
macro re-weighting of its prior + exact Bayesian scoring with snapping + measured coefficient coverage). Each ingredient has precedent:
exhaustive SR with MDL (Bartlett et al. 2023), sparse libraries (SINDy/FFX/BGNLM), Bayesian formula posteriors (BSR, BMS, VaSST),
EML grammars (Odrzywołek; Erez 2605.02972 for ODEs). Our search is exhaustive-plus-beam, not MCMC, so it does not scale to large
grammars the way BMS / PySR do.
