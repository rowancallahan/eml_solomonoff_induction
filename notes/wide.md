# Wide multivariable EML regression (`wide_eml.py`, `bench_wide.py`)
**Model.** One sparse linear layer on top of a fixed library of EML trees. The output node is the identity or exp (= eml(·,1)):
E[y] = linkinv(a + Σ_k b_k z_k T_k(x)), with link ∈ {id, log}.
- **T_k (library):** every pure-EML tree of depth ≤ D over the leaves {1, x_1..x_p}. Trees are deduplicated up to a + c·T by a
  numerical fingerprint at random points in the input box. Any column that is complex or non-finite on the data is dropped.
- **Optional weighted units ("+mono"):** exp(Σ_j c_j·eml(1, x_j)) = Π x_j^c_j, with at most 3 variables and c_j ∈ {±½, ±1, ±3/2, ±2, ±3}.
  This is one EML node whose input is a rational-weighted sum, i.e. a neuron with exp activation and quantized weights.
- **Prior:** z_k ~ Bernoulli(ρ·2^-bits_k / Z), with ρ = 1. The width is ~Poisson(1) and cheaper trees come first.
  - A free coefficient b_k costs the exact Gaussian evidence ratio, with prior b ~ N(0, sd(y)/sd(T_k)).
  - A coefficient snapped to a rational p/q costs 1 + 2·log2(|p|+1) + 2·log2(q) bits.
- **Score:** profiled Gaussian likelihood on the y scale (Gauss-Newton for the log link) plus the log prior.
- **Candidate sets** come from one of two proposal methods:
  - (a) **enumeration:** all subsets of size ≤ 4 of the 24 cheapest columns, all pairs (from the Gram matrix), and a beam to sizes 3 and 4.
  - (b) **SVI:** relaxed-Bernoulli gates (logistic reparametrisation) with b ~ N(0,1), AutoNormal guide, temperature 1 → 0.05.
    Proposals are all subsets of the 8 columns with the highest q(z=1) at each checkpoint.

  Either way, the 60 best sets by a cheap weighted-least-squares score, plus all their subsets, are scored exactly over every rational snapping.
  The log link is screened with one IRLS step around the best identity fit.
- **Output:** a posterior over (set, link, snapping). Mass is also summed over formulas that compute the same fitted function.

**Library sizes** (distinct functions; p ≥ 3 at D = 3 measured on a 40-point sample; `results/wide_libsizes.jsonl`):

| p | D=1 | D=2 | D=3 | D=2 + mono units |
|---|---|---|---|---|
| 1 | 3 | 22 | 290 | 30 (D=3: 298) |
| 2 | 8 | 102 | 2,920 | 218 |
| 3 | 15 | 294 | 11,477 | 1,618 |
| 4 | 24 | 619 | 45,509 | 5,251 |

The benchmark uses D=3 for p=1 and D=2 for p ≥ 2.

**Benchmark.** 18 targets, 300 points, positive input boxes, 2 noise levels (1% relative, N(0, 0.05²) absolute), 3 seeds (108 runs per method).
Recovery means all three of:
- the top formula, with its free constants refit to the noiseless target on 2,000 fresh points (rationals kept fixed),
  has max relative error < 1e-8;
- no free term refits to ~0;
- the intercept a is allowed.

gplearn: defaults (population 1000, 20 generations), functions {add, sub, mul, div, sqrt, log}, with the same constant-refit check (more lenient: superfluous terms are allowed).
PySR was skipped: the Julia download hosts are blocked by the network proxy (HTTP 403).

| target (6 runs each) | enum | SVI | pure-EML lib (no mono) | gplearn |
|---|---|---|---|---|
| x², sqrt x, x·y, x/y | 24/24 | 24/24 | 24/24 | 24/24 |
| x³, Kepler 2a^1.5 | 12/12 | 12/12 | 12/12 | 8/12 |
| Arrhenius 3e^(-2/T) | 6 | 6 | 6 | 0 |
| Gaussian e^(-x²/2) | 5 | 3 | 0 | 0 |
| ½mv² | 5 | 5 | 4 | 2 |
| I.6.2 normal(θ;σ) | 4 | 4 | 0 | 0 |
| gravity Gm1m2/r², ideal gas PV/T | 12/12 | 4/12 | 12/12 | 4/12 |
| ½mv² + mgh, I.13.12 Gm1m2(1/r2 − 1/r1) | 12/12 | 0/12 | 0/12 | 0/12 |
| Coulomb q1q2/(4πεr²), I.34.8 qvB/p (4 variables) | 12/12 | 2/12 | 12/12 | 2/12 |
| sin x, I.10.7 m0/√(1−v²/c²) (**not representable**) | 0/12 | 0/12 | 0/12 | 0/12 |
| **total** (96 runs are representable) | **92/108** | 60/108 | 70/108 | 40/108 |
| median s/run (1 core) | 3.2 | 13.9 | 5.5 | 5.9 |

Figures: `figures/wide_recovery.png` (per target), `figures/wide_posterior.png` (posterior over formulas, Gaussian),
`figures/wide_examples.png` (fits). Raw results: `results/wide_{enum,svi,enum_nomono,gplearn}.jsonl` (top-3 formulas with masses).

**Examples** (absolute noise, seed 0; `python wide_examples.py`; coefficients are ± 1 sd before snapping):

| target | top fit | coefficients → snapped | mass | gplearn (R²) |
|---|---|---|---|---|
| x² | 0.9998 x² [log] | b = −1.998 ± .003 → −2 | .97 | mul(X0,X0) (.9997) |
| x·y | 0.9995 x1x2 | −1.001 ± .002, −1.001 ± .002 → −1, −1 | .98 | mul(X1,X0) (.9993) |
| G m1m2/r² (G = 6.674) | **6.673** m1m2/r² | −0.9999 ± .0004, −0.9998 ± .0003, 2.000 ± .0003 → −1, −1, 2 | 1.00 | sqrt(…0.042…), 20+ nodes (.9994), wrong structure |
| m v²/2 | **0.4998** m v² | −1.000 ± .002, −2.001 ± .003 → −1, −2 | .98 | 0.483·X0·X1² (.9971), exact once 0.483 is refit |
| 3 exp(−2/T) | **2.992** exp(−b e^e/T) | b = −0.1314 ± .0011, so E = −b e^e = **1.991 ± .017** | .51 | log(X0/−0.677) (.9822) |
| m0/√(1−v²/c²) (miss) | 15.41 m0 exp(0.96 v³/c³ − e) | −1.006 ± .005 → −1; 0.960 ± .010 | .86 | X0 + 0.122 (.873) |

In the log-link fits, the b's multiply eml(1, x_j) = e − ln x_j, so x^k shows up as b = −k.

**Conclusions (honest).**
1. **Width rescues the classic targets that depth cannot reach.** x², x·y, Newton gravity, Coulomb and qvB/p need K ≥ 17
   pure-EML trees (out of reach by depth). Here they become a log-link layer over depth-1 trees eml(1, x_j) with
   small-integer weights: exp(Σ b_j (e − ln x_j)) = C·Π x_j^-b_j. Rational snapping then recovers the exponents exactly.
   The pure-EML library alone, with no extra units, gets every pure power law (70/108).
   The weighted exp-units are needed for:
   - sums of monomials (½mv² + mgh, I.13.12);
   - exp of a monomial (Gaussian, I.6.2).
2. **Exact scoring of enumerated sparse sets does the work, again.** At the same exact-scoring budget (60 sets plus subsets per link),
   SVI proposals recover 60/108 vs 92/108. All 34 cases SVI misses and enumeration recovers are search failures:
   the true set scores higher but SVI never proposed it.
   - Mean-field relaxed gates over ~5k columns spread q(z=1) across correlated columns.
     The width-4 power laws, whose every subset fits badly, are the worst case.
   - SVI is also about 4x slower here. The relaxation is kept only as an option.
3. **Remaining enumeration failures (4 of 96 representable runs):**
   - 2 are posterior failures: Gaussian at absolute noise (a cheaper exp(−eˣ/3)-type tree wins), and ½mv² (rel, seed 1),
     where an extra small term wins and the truth is rank 2.
   - 2 are search failures: I.6.2 at absolute noise, where the signal is small and the cheap screen ranks the truth too low.
4. **Not representable:** sin/cos (they need complex intermediate values, which we drop), and anything with a sum inside a power or
   log, e.g. √(1 − v²/c²) or (m1r1 + m2r2)/(m1 + m2).
   - These need depth inside the units, which the depth-2 library does not provide.
   - In those cases the posterior returns a good approximation (R² .996), not the law.
5. **Vs gplearn (40/108):**
   - gplearn matches on single products and powers.
   - It fails Arrhenius and Gaussian (no exp in its function set, as specified), gravity (constants), sums of monomials, and most 3–4-variable laws.
6. **What width buys vs depth:**
   - The library grows ~(p+1+n)^2 per depth level (p=4: 24 → 619 → 45k), while a width-≤4 layer over a small library costs
     C(K,4) subsets, with exhaustive search only over the cheapest columns.
   - Classic physics laws are shallow and wide: power laws, products and short sums. Width with rational weights is the right
     axis for them; depth is only needed for nested non-polynomial structure.
7. **Caveats:**
   - Recovery allows an intercept and refits the free constants.
   - The likelihood is homoscedastic even under relative noise.
   - wide_eml.py is 190 lines, not ≤ 120.
   - Closest prior art is exhaustive symbolic regression with MDL (Bartlett, Desmond & Ferreira 2023) and sparse-library
     regression (SINDy/FFX). The new piece is that the library is a complete one-operator grammar (EML) and the output is a Bayesian posterior over formulas.
