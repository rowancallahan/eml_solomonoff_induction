# Graph model v2: one posterior over EML graphs (branch graph-v2)

Code: `graph_eml.py` (361 lines, model + sampler) and `bench_unified.py` (139 lines, suites): 500 lines for the headline path. `report_v2.py` makes the tables and figure, `check_v2.py` holds the checks.
Results: `results/v2_*.jsonl`. Figure: `figures/v2_recovery.png`. Reproduce: `./par.sh SUITE` (4 processes), then `python report_v2.py`.

![recovery](../figures/v2_recovery.png)

The specialized bars use each pipeline's own runs: single = 13 targets x 3 seeds, ode = 8 equations. Linreg has no specialized bar: the support sampler was removed from this branch (it is the informed move restricted to leaves); at fa6b1a6 it recovered the exact support in 50/60 runs and cannot represent interactions.

## Verdict

- The scoring diagnosis was right. With the mean as graph output, an exp top node, a set noise term and marginalised constants, the true structure outscores the old MAP on the three check targets by 6.5, 8.9 and 9.3 nats, and the same sampler family now finds it.
- Classic: 207/240. Old graph model 110, macro pipeline 211. **It does not match the macro pipeline: 4 runs short** (logistic 4/6 vs 5/6, Haldane 0/6 vs 2/6, Hill n=3 4/6 vs 6/6, Doppler 5/6 vs 6/6; competitive inhibition 2/6 vs 0/6). 2x faster (16.0 s vs 31.4 s median).
- Wide: 93/108 (95 with the domain rule). Enumeration 92, old graph 76. Matches, but 3.4x slower than enumeration (11.0 s vs 3.2 s).
- Sanity: 80/80, exact roots 80/80, no spurious term, coefficients equal to OLS to 1e-13. Slower than the old graph model here (8.4 s vs 1.6 s).
- Linear regimes: 48/60. Everything with N = 2000 is recovered, including the interaction (p up to 1000), except one seed at p = 250 with one false positive. p > n without interaction 10/10. **p > n with an interaction 0/10, and that is a search failure**: the true graph outscores the reported MAP in 10/10 runs by 7-19 nats. **Slow: 28-110 s** (the leaf-only support sampler took 0.1-8 s).
- Autofe 18/21 (old 17). ODE 8/8 (old 8/8). Single-variable 8/19 (old 7/19): **well below the EML-tree SVI** on its own targets.
- Error bars: 90% Laplace intervals cover the noiseless-refit constants 95.7% (classic, 540 constants), 96.7% (wide), 88.7% (sanity). Slightly conservative on the nonlinear suites.
- Chains agree in 66-100% of chain-runs on the equation suites (classic 0.71, wide 0.66), 63% on linreg, 59% on single. The sampler is exact (checks below) but does not mix well in the run length used; see the cost of the line-budget cut below.
- So: one model, one posterior, clearly better than the old graph model everywhere, equal or better than the specialized pipeline on wide, ode and the linear regimes, a few runs short on classic, clearly short on single, and not fast for large p.

## Model (what is scored)

    G = (top, S)        mu = a + sum_k b_k root_k            (top = 0)
                        mu = eml(a + sum_k b_k root_k, 1)    (top = 1: the exp is one more node, 2 bits)
    root = tree over x_j; nodes: eml, add, mul, sub, div, sq, cube, sqrt, inv, neg, exp, ln, sin, cos, c*., c+.
    log2 p(G) = log2 K! - sum log2 m_i! - (K + 1) - bits(S) - 2 top
    y ~ Normal(mu, sigma) | LogNormal(ln mu, sigma) | Poisson(mu)        (set per run)

- Steps 1-2. No link mechanism: the output is the mean; `wrap` toggles the exp top or wraps a node. Evidence is the closed-form g-prior (g = N) when the mean is linear (Normal + top 0, LogNormal + top 1). Otherwise Levenberg-Marquardt from an IRLS working-response start, then the same formula with RSS at the optimum (Laplace with unit-information priors). Poisson uses deviance residuals in the same optimiser; it is implemented but no suite here exercises it.
- Step 3. A constant is a node `c*.` or `c+.` with a free real, charged 1/2 log2 N bits by the Laplace term, or a small rational at `rat_bits` (tried after the run by `polish`, which also drops superfluous constants). No constant grid in the target; grids are only starting values.
- Step 4. S is a canonical multiset: commutative arguments sorted, K! / prod m_i! orderings counted once, a repeated constant-free subgraph costs a pointer. A constant-free root that equals a cheaper library tree up to a + b*root is not a state (one tree per affine class). A rank-deficient Jacobian (singular value ratio < 1e-5) has evidence 0, which removes redundant constants and cancelling duplicates.
- Step 5. K ~ Geometric(1/2), roots i.i.d. from 2^-bits as a multiset. This is the limit of the BB(1, M) inclusion prior over a base measure; on leaves it gives (K + 1) / (2 p Z) per extra root, against (K + 1) / (2p - K - 1) for BB(1, p).
- **Change not in the brief: the bit prices are Kraft-normalised** (+1.94 bits per symbol, Z = 3.83). The macro BITS are not a prefix code. In a finite library that is harmless. On an unbounded graph space unary chains have total weight 1.7^n, so function-preserving junk such as `sin(ln(cos(sq(sq(exp(c x))))))` has unbounded prior mass, and chains sat in it. With the normalised code the prior is a proper grammar and the prior proposal equals the prior.

## Inference (free; the target above is never changed)

- Pool: leaves + shallow trees from the same node types (depth 2 for p <= 4, depth 1 for p <= 12, plus ln(.), ln(. + c), 1/(. + c) on top), priced by the same `bits`, constants on a grid plus one refined variant per tree. Screened to 600-900 columns per run.
- Moves, all MH on the exact evidence: informed add / delete / swap with rank-1 updates and Barker weights (the earlier linear support sampler, generalised to the pool); block moves 2 -> 2, 1 -> 2, 2 -> 1 from a pair table given the other roots; subtree regrow from the prior; wrap / unwrap. Two temperatures, 4 chains: two start at the best exactly scored screen entry (singles and pairs, both tops), two at the empty graph.
- p > 12: stage 1 on the leaves, stage 2 adds the library over the variables in the chains' states. Chains start from a greedy forward-selection path (best prefix, and its overfitted end).
- The exp top is only proposed when more than half of y is positive. The pool, the greedy start and the 40-sweep run length are truncations of the search, not of the target.
- Accepted moves on classic (cold chains): informed 9186, block 3010, wrap 690, edit 202.
- **Cost of the 500-line cut.** The first complete version (fa6b1a6, 606 lines) also had a state-level independence proposal from the screen and a root-level one, each mixed with the prior. Removing them left recovery unchanged on every suite (classic 205 -> 206, the +1 being a run that no longer finds a better-scoring approximant) but lowered chain agreement (classic 0.84 -> 0.71, wide 0.82 -> 0.66) and the MAP log posterior in 8 classic runs (higher in 4). Without them a chain that enters an off-pool state has no fast way back.

## Numeric checks

check13 allometric 3.4 M^0.75: truth -465.09, old MAP -471.63, difference 6.54 nats

check13 Michaelis-Menten 2 S/(0.5 + S): truth 654.42, old MAP 645.54, difference 8.89 nats

check13 Arrhenius 5 exp(-4/T): truth 514.35, old MAP 505.07, difference 9.28 nats

mixcheck linear p=3, weak signal: visit [0.621, 0.173, 0.072, 0.026, 0.017, 0.012] vs mass [0.645, 0.161, 0.073, 0.028, 0.014, 0.014] (max abs diff 0.024, of shares among these 6: 0.016); per-chain visit of the top 2: [[0.59, 0.2], [0.66, 0.15], [0.62, 0.16], [0.6, 0.22], [0.62, 0.16], [0.6, 0.19], [0.62, 0.17], [0.66, 0.14]]

mixcheck Michaelis-Menten, N=40, 5% noise: visit [0.487, 0.075, 0.014, 0.012, 0.01, 0.009] vs mass [0.711, 0.107, 0.018, 0.016, 0.014, 0.013] (max abs diff 0.224, of shares among these 6: 0.006); per-chain visit of the top 2: [[0.11, 0.02], [0.76, 0.13], [0.73, 0.12], [0.24, 0.03], [0.8, 0.11], [0.25, 0.04], [0.78, 0.12], [0.22, 0.04]]

kernelcheck: 16 state pairs over 4 moves, max |empirical - used| outside the multi-path range = 0.300 (max se 0.155)

- kernelcheck asserts, for each of the 4 moves, that the log proposal ratio it uses equals the log ratio of empirical proposal frequencies in both directions (20000 proposals each way, 4 state pairs per move; `block` reaches a state by several paths, each with its own ratio, so a range is checked).
- mixcheck: shares among the top six structures agree with the posterior mass to 0.016 and 0.006. On the nonlinear problem the raw visit frequency of the MAP is 0.49 against a mass of 0.71: one chain of eight spent most of its run in an off-pool state (visit 0.11). With the independence proposals this gap was 0.65 vs 0.73.

## Results

| suite | v2, generating noise | v2, domain rule | old graph model | specialized pipeline | v2 s/run (median) | old s | specialized s | chains agree | MAP mass | 90% interval coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| sanity | 80/80 | 80/80 | 80/80 | - | 8.2 | 1.6 |  - | 0.92 | 0.97 | 0.887 (380) |
| linreg | 48/60 | = | - | - | 39.9 | - | - | 0.63 | 0.89 | - |
| classic | 207/240 | 206/240 | 110/240 | macro grammar: 211/240 | 16.0 | 38.0 |  31.4 | 0.67 | 0.89 | 0.958 (551) |
| wide | 93/108 | 95/108 | 76/108 | enumeration: 92/108 | 11.0 | 40.0 |  3.2 | 0.66 | 0.95 | 0.967 (214) |
| autofe | 18/21 | 18/21 | 17/21 | - | 16.9 | 6.7 |  - | 0.77 | 0.96 | 1.000 (72) |
| single | 8/19 | 8/19 | 7/19 | EML tree SVI, depth 4 (13 targets x 3 seeds): 29/39 | 5.2 | 16.1 |  8.2 | 0.59 | 0.81 | - |
| ode | 8/8 | 8/8 | 8/8 | wide EML + Fourier unit: 7/8 | 4.5 | 11.8 | - | 1.00 | 0.98 | 1.000 (20) |

- `domain rule`: when y > 0 the model is run with Normal and LogNormal and the higher log marginal likelihood (log-sum over scored structures) is kept. It changes little: 204 vs 205 on classic, 95 vs 93 on wide.
- `chains agree`: fraction of chains whose modal structure in the second half equals the reported MAP. `MAP mass`: among scored structures, so an upper bound.
- Old and specialized seconds are from their own earlier runs on other hardware sessions; treat ratios below 2 as ties.

| linreg regime | p | N | v2 exact | tp / k | fp | interaction found | v2 test R2 | oracle R2 | v2 s | lasso exact | lasso fp | lasso s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p100 | 100 | 2000 | 5/5 | 5.0 / 5 | 0.0 | - | 0.990 | 0.990 | 36 | 0/5 | 16.4 | 0.0 |
| p250 | 250 | 2000 | 4/5 | 12.0 / 12 | 0.2 | - | 0.990 | 0.990 | 42 | 0/5 | 36.0 | 0.1 |
| p500 | 500 | 2000 | 5/5 | 25.0 / 25 | 0.0 | - | 0.990 | 0.990 | 73 | 0/5 | 52.0 | 0.2 |
| p1000 | 1000 | 2000 | 5/5 | 50.0 / 50 | 0.0 | - | 0.990 | 0.990 | 102 | 0/5 | 121.4 | 0.5 |
| p100_int | 100 | 2000 | 5/5 | 5.0 / 5 | 0.0 | 5 | 0.990 | 0.776 | 30 | 0/5 | 11.0 | 0.0 |
| p250_int | 250 | 2000 | 4/5 | 12.0 / 12 | 0.2 | 5 | 0.990 | 0.896 | 44 | 0/5 | 30.8 | 0.1 |
| p500_int | 500 | 2000 | 5/5 | 25.0 / 25 | 0.0 | 5 | 0.990 | 0.942 | 62 | 0/5 | 51.8 | 0.1 |
| p1000_int | 1000 | 2000 | 5/5 | 50.0 / 50 | 0.0 | 5 | 0.990 | 0.967 | 93 | 0/5 | 115.8 | 0.7 |
| p500_n50 | 500 | 50 | 5/5 | 5.0 / 5 | 0.0 | - | 0.988 | 0.988 | 11 | 0/5 | 34.2 | 0.0 |
| p1000_n50 | 1000 | 50 | 5/5 | 5.0 / 5 | 0.0 | - | 0.989 | 0.989 | 14 | 0/5 | 31.4 | 0.1 |
| p500_n50_int | 500 | 50 | 0/5 | 1.4 / 5 | 0.2 | 0 | 0.262 | 0.736 | 8 | 0/5 | 9.0 | 0.0 |
| p1000_n50_int | 1000 | 50 | 0/5 | 0.4 / 5 | 0.0 | 0 | 0.059 | 0.724 | 8 | 0/5 | 18.0 | 0.1 |

- p > n with interaction (`results/v2_gap_pn.jsonl`): the true graph (5 inputs + the product) outscores the reported MAP in 10/10 runs, by 7.1 to 19.3 nats. The main effects alone score below the empty graph in 9/10, so no greedy or single-move path leads there. A search failure, not a prior decision.

| sanity case | passed | exact roots | spurious terms | domain rule noise | max abs(coef - OLS) / OLS sd | max se / OLS se | s |
|---|---|---|---|---|---|---|---|
| lin p=3 sparse | 10/10 | 10/10 | 0 | normal | 3.5e-14 | 1.000 | 11.8 |
| lin p=3 dense | 10/10 | 10/10 | 0 | normal | 5.9e-14 | 1.000 | 11.6 |
| lin p=5 sparse | 10/10 | 10/10 | 0 | normal | 2.4e-14 | 1.000 | 6.4 |
| lin p=5 dense | 10/10 | 10/10 | 0 | normal | 4.4e-14 | 1.000 | 6.9 |
| lin p=10 sparse | 10/10 | 10/10 | 0 | normal | 3.3e-14 | 1.000 | 8.0 |
| lin p=10 dense | 10/10 | 10/10 | 0 | normal | 5.8e-14 | 1.000 | 7.4 |
| allometric p=1 | 10/10 | 10/10 | 0 | lognormal | 1.9e-13 | 1.000 | 7.0 |
| powlaw2 p=2 | 10/10 | 10/10 | 0 | lognormal | 1.9e-13 | 1.000 | 16.6 |

| classic target | p | v2 | v2 rule | old graph | macro | v2 s | macro s | v2 MAP (seed 0, 1% noise) |
|---|---|---|---|---|---|---|---|---|
| gravity G m1 m2/r^2 | 3 | 6/6 | 6/6 | 5/6 | 6/6 | 33 | 65 | `mul(div(x2, sq(x3)), x1)` |
| Coulomb q1 q2/(4 pi eps r^2) | 4 | 6/6 | 6/6 | 2/6 | 6/6 | 42 | 72 | `exp: ln(mul(div(x2, x3), x1)) + ln(x4)` |
| kinetic m v^2/2 | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 14 | 30 | `mul(sq(x2), x1)` |
| potential m g h | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 10 | 31 | `mul(x1, x2)` |
| grav. potential G M m/r | 3 | 6/6 | 6/6 | 6/6 | 6/6 | 20 | 37 | `mul(div(x2, x3), x1)` |
| Kepler T = 2pi sqrt(a^3/(G M)) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 16 | 32 | `exp: ln(x1) + ln(x2)` |
| pendulum 2pi sqrt(L/g) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 12 | 29 | `sqrt(div(x1, x2))` |
| ideal gas n R T/V | 3 | 6/6 | 6/6 | 6/6 | 6/6 | 17 | 29 | `mul(div(x2, x3), x1)` |
| Snell n2 = n1 sin t1/sin t2 | 3 | 6/6 | 6/6 | 3/6 | 6/6 | 30 | 40 | `exp: ln(mul(sin(x2), x1)) + ln(sin(x3))` |
| relativistic m0/sqrt(1-v^2/c^2) | 3 | 0/6 | 0/6 | 0/6 | 0/6 | 23 | 47 | `exp: div(x3, x2) + inv((c + div(x3, x2))) + ln(x1)` |
| Gaussian exp(-x^2/2) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 10 | 14 | `exp: sq(x1)` |
| I.6.2 normal(th; sig) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 29 | 68 | `exp: ln(x2) + sq(div(x1, x2))` |
| Doppler f0 c/(c - v) | 3 | 5/6 | 5/6 | 5/6 | 6/6 | 25 | 36 | `exp: ln(mul(x1, x3)) + ln(sub(x3, x2))` |
| centripetal m v^2/r | 3 | 6/6 | 6/6 | 4/6 | 6/6 | 27 | 39 | `exp: ln(div(x1, x3)) + ln(x2)` |
| spring k x^2/2 | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 12 | 23 | `mul(sq(x2), x1)` |
| projectile v^2 sin(2 th)/g | 3 | 6/6 | 5/6 | 3/6 | 6/6 | 27 | 44 | `exp: ln(div(x3, sin(c*x2))) + ln(x1)` |
| Stefan-Boltzmann 5.67 A T^4 | 2 | 6/6 | 6/6 | 4/6 | 6/6 | 21 | 32 | `exp: ln(x1) + ln(x2)` |
| Lorentz q (E + v B) | 4 | 6/6 | 6/6 | 6/6 | 6/6 | 29 | 51 | `mul(mul(x3, x4), x1) + mul(x1, x2)` |
| sin x | 1 | 6/6 | 6/6 | 6/6 | 6/6 | 10 | 11 | `sin(x1)` |
| oscillator A cos(1.5 t) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 18 | 66 | `mul(cos(c*x2), x1)` |
| damped exp(-0.3 t) cos(2 t) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 20 | 57 | `mul(cos(c*x1), exp(c*x1))` |
| x^2 + y^2 | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 15 | 25 | `add(sq(x1), sq(x2))` |
| distance sqrt(x^2 + y^2) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 16 | 25 | `exp: ln(add(sq(x1), sq(x2)))` |
| Planck nu^3/(exp(nu/T) - 1) | 2 | 0/6 | 0/6 | 0/6 | 0/6 | 26 | 58 | `exp: div(x1, x2) + ln(x1) + ln(x2)` |
| Michaelis-Menten 2 S/(0.5 + S) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 5 | 17 | `inv((c + x1))` |
| Hill n=2 1.5 S^2/(1 + S^2) | 1 | 6/6 | 6/6 | 4/6 | 6/6 | 9 | 16 | `inv((c + sq(x1)))` |
| Hill n=3 S^3/(1.2^3 + S^3) | 1 | 4/6 | 4/6 | 0/6 | 6/6 | 14 | 19 | `inv((c + cube(x1)))` |
| Monod 0.8 S/(2 + S) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 6 | 13 | `inv((c + x1))` |
| logistic 10/(1 + 9 exp(-0.8 t)) | 1 | 4/6 | 4/6 | 0/6 | 5/6 | 10 | 24 | `inv((c + exp(c*x1)))` |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 11 | 27 | `exp: exp(c*x1)` |
| allometric 3.4 M^0.75 | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 6 | 14 | `exp: ln(x1)` |
| Arrhenius 5 exp(-4/T) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 8 | 16 | `exp: inv(x1)` |
| Q10 2 * 2.3^((T-20)/10) | 1 | 6/6 | 6/6 | 3/6 | 6/6 | 5 | 16 | `exp: x1` |
| half-life N0 2^(-t/tau) | 3 | 6/6 | 6/6 | 0/6 | 6/6 | 49 | 68 | `exp: div(x2, x3) + ln(x1)` |
| competitive inhib. 2 S/(0.5(1 + I/0.3) + S) | 2 | 2/6 | 2/6 | 0/6 | 0/6 | 23 | 46 | `exp: inv((c + div(sqrt(x1), x2))) + inv((c + x1)) + x2` |
| Lineweaver-Burk 1/v = 0.25/S + 0.5 | 1 | 6/6 | 6/6 | 6/6 | 6/6 | 5 | 18 | `inv(x1)` |
| Haldane 2 S/(0.5 + S + S^2/3) | 1 | 0/6 | 0/6 | 0/6 | 2/6 | 12 | 25 | `exp: ln((c + x1)) + ln(x1)` |
| Henderson-Hasselbalch 4.76 + log10(A/HA) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 14 | 27 | `ln(div(x1, x2))` |
| Nernst 0.0862 T ln(Co/Ci) | 3 | 6/6 | 6/6 | 5/6 | 6/6 | 25 | 34 | `exp: ln(ln(div(x2, x3))) + ln(x1)` |
| Bateman 5(exp(-0.2 t) - exp(-1.5 t)) | 1 | 0/6 | 0/6 | 0/6 | 0/6 | 17 | 37 | `exp: cos(ln(x1)) + ln(x1) + x1` |

- Hill, Monod and Michaelis-Menten are found as `a + b / (c + x^n)` under the Normal top rather than the pipeline's log form. Before `1/(. + c)` was added to the shallow library these were 13 search failures in which the truth outscored the reported MAP by 1.4-4 nats.
- logistic (3 misses) and Haldane: the reported MAP outscores the truth (by 1.2 nats in the two logistic cases checked, 2-9 nats for Haldane). These are prior decisions at 5% noise, not search failures. The one Haldane run now counted as recovered reports the truth at 823.2 although an approximant scoring 827.0 exists and was found by the earlier sampler.
- relativistic, Planck, competitive inhibition, Bateman: 0/6 for every method. Bateman needs two copies of `exp(c x)`; the multiset allows it but only the prior-mixture moves propose it.

| wide target | v2 | v2 rule | old graph | enumeration |
|---|---|---|---|---|
| x^2 | 6/6 | 6/6 | 6/6 | 6/6 |
| x^3 | 6/6 | 6/6 | 6/6 | 6/6 |
| sqrt(x) | 6/6 | 6/6 | 6/6 | 6/6 |
| Kepler 2 a^1.5 | 6/6 | 6/6 | 6/6 | 6/6 |
| Arrhenius 3 exp(-2/T) | 6/6 | 6/6 | 0/6 | 6/6 |
| Gaussian exp(-x^2/2) | 5/6 | 5/6 | 3/6 | 5/6 |
| sin(x) | 6/6 | 6/6 | 6/6 | 0/6 |
| x*y | 6/6 | 6/6 | 6/6 | 6/6 |
| x/y | 6/6 | 6/6 | 6/6 | 6/6 |
| KE m v^2/2 | 6/6 | 6/6 | 6/6 | 5/6 |
| I.6.2 normal(th; sig) | 3/6 | 3/6 | 3/6 | 4/6 |
| gravity G m1 m2/r^2 | 6/6 | 6/6 | 6/6 | 6/6 |
| ideal gas P V/T | 6/6 | 6/6 | 6/6 | 6/6 |
| KE+PE m v^2/2 + m g h | 6/6 | 6/6 | 1/6 | 6/6 |
| I.10.7 m0/sqrt(1-v^2/c^2) | 0/6 | 0/6 | 0/6 | 0/6 |
| I.12.2 Coulomb q1 q2/(4 pi eps r^2) | 4/6 | 4/6 | 3/6 | 6/6 |
| I.34.8 q v B/p | 6/6 | 5/6 | 6/6 | 6/6 |
| I.13.12 G m1 m2 (1/r2 - 1/r1) | 3/6 | 6/6 | 0/6 | 6/6 |

- 12 of the 15 wide misses are additive-noise ("abs") runs with low signal-to-noise; the other 3 are I.10.7, which no method recovers. For Coulomb, I.6.2 and I.13.12 the truth outscored what an earlier run reported by 20-50 nats (exp top not proposed because more than 10% of y was negative, pair table too small). After fixing both, 3/6 each remain; those were not rechecked individually.

| autofe target | v2 | old graph | v2 MAP (first run) |
|---|---|---|---|
| linear | 3/3 | 3/3 | `x1 + x2 + x3` |
| lin+x1x2 | 3/3 | 3/3 | `mul(x1, x2) + x1 + x2 + x3` |
| lin+x3/x4 | 3/3 | 3/3 | `div(x3, x4) + x1 + x2 + x3` |
| lin+ln | 3/3 | 3/3 | `ln(x3) + x1 + x2 + x3` |
| gravity | 3/3 | 2/3 | `exp: ln(mul(x1, x2)) + ln(x3)` |
| single-exp | 3/3 | 3/3 | `exp: x1` |
| lin+exp | 0/3 | 0/3 | `ln((c + x2)) + x1 + x3` |

| single target | v2 | old graph | v2 MAP (first run) |
|---|---|---|---|
| exp(x) | 1/1 | 1/1 | `exp(x1)` |
| 1/x | 1/1 | 1/1 | `inv(x1)` |
| ln(e-ln(x)) | 0/1 | 0/1 | `ln(x1) + x1` |
| T4c (9 nodes) | 0/1 | 0/1 | `ln((c + x1)) + x1` |
| T5d (10 nodes) | 0/1 | 0/1 | `cos(c*x1) + inv(ln(x1)) + inv((1 + cube(cube(x1)))) + inv((c + exp(c*x1))) + sin` |
| e-ln(x) | 1/1 | 1/1 | `ln(x1)` |
| exp(exp(x)) | 1/1 | 0/1 | `exp(exp(x1))` |
| exp(-exp(x)) | 0/1 | 0/1 | `sin(c*x1) + x1` |
| T5a (10 nodes) | 0/1 | 0/1 | `ln(x1) + x1` |
| T5e (13 nodes) | 0/1 | 0/1 | `inv((c + sq(exp(c*sq(cos(x1))))))` |
| exp(x)-ln(x) | 1/1 | 1/1 | `exp(x1) + ln(x1)` |
| ln(x) | 1/1 | 1/1 | `ln(x1)` |
| T4a (7 nodes) | 0/1 | 0/1 | `exp(x1) + inv(exp(x1))` |
| T5b (11 nodes) | 0/1 | 0/1 | `exp(sin(c*sin(x1))) + inv((c + x1)) + sin(x1)` |
| T5f (13 nodes) | 0/1 | 0/1 | `exp: cos(c*x1) + sub(cube(x1), cos(c*x1))` |
| x | 1/1 | 1/1 | `x1` |
| exp(-x) | 1/1 | 1/1 | `inv(exp(x1))` |
| T4b (8 nodes) | 0/1 | 0/1 | `ln((c + sq(x1))) + sq(x1)` |
| T5c (9 nodes) | 0/1 | 0/1 | `exp: add(cos(c*x1), cube(x1)) + cos(cube(x1)) + exp(cube(x1)) + sub(exp(x1), sin` |

- `exp(-exp(x))` needs `inv(exp(exp(x)))`, depth 3, outside the shallow library; `ln(e - ln x)` is in the library and loses to `ln(x) + x`. Not diagnosed further. The T4 / T5 targets are random pure-EML trees that no method recovers.

| ode target | v2 | old graph | v2 MAP (first run) |
|---|---|---|---|
| exp decay: dx/dt = -0.7*x | 1/1 | 1/1 | `x1` |
| pendulum: dth/dt = w | 1/1 | 1/1 | `x2` |
| pendulum: dw/dt = -9.81*sin(th) | 1/1 | 1/1 | `sin(x1)` |
| logistic: dx/dt = 1.3*x - 0.13*x**2 | 1/1 | 1/1 | `sq(x1) + x1` |
| damped oscillator: dx/dt = v | 1/1 | 1/1 | `x2` |
| damped oscillator: dv/dt = -4*x - 0.3*v | 1/1 | 1/1 | `x1 + x2` |
| Lotka-Volterra: dx/dt = 2/3*x - 4/3*x*y | 1/1 | 1/1 | `mul(x1, x2) + x1` |
| Lotka-Volterra: dy/dt = x*y - y | 1/1 | 1/1 | `mul(x1, x2) + x2` |

## Reproducibility and review budget

- All rows in `results/v2_{sanity,linreg,classic,wide,autofe,single,ode}.jsonl` and the check files come from one code version (commit b0301de for the code, results in the commits after it). Runs are deterministic given (target, seed, noise): at fa6b1a6 a complete rerun reproduced the MAP in 536 of 536 runs.
- fa6b1a6 fixes one bug found by the deep-search branch: two copies of a free-constant tree reached without given constants started at the same value and scored -inf. Copies now start at different grid variants (up to 6 tries). Bateman's two exponentials then score 401.9 from a cold start; no benchmark row changed.
- Line counts: `graph_eml.py` 321 + `bench_unified.py` 178 = **499 lines** for model, scoring, driver and plot. `check_v2.py` (58) is outside that path. `linreg_mcmc.py` was deleted.
- Requested by the coordinator and **not done**: Zellner-Siow prior on g and BMA prediction intervals; exact constant codes (`codes.py`); a diagnosis of the Poisson suite run by another session (22/48 there); the regression check on three odd-term extrapolation cases (that harness is not on this branch); the new autofe simulator (this suite uses the 21-run stub). Deep moves and the DiscreteHMCGibbs cross-check were reassigned to other sessions.
- The constant intervals reported here are flat-prior Laplace intervals (s^2 (J'J)^-1), not g-prior intervals.

## Second fast-path merge (commit fbadc8b): current code

- `origin/fast-path` 65bad79 merged with a merge commit. It puts a `deep` move (context swap around a sub-subtree) into the headline sampler, removes the subtree-regrow move `edit`, and moves the wide / autofe / single / ode drivers to `bench_suites.py`. Headline code: `graph_eml.py` 401 + `bench_unified.py` 99 = 500 lines. The fixed-start fits and the Kraft-valid code are unchanged (`check_v2.py kraft` passes).
- That branch's own rows on this code (`results/final_*.jsonl`): sanity 80/80, **classic 212/240** (macro pipeline 211), odd-term 15/16. Verified here on the merged commit: all 80 sanity runs and a 60-run classic spot check (20 targets) reproduce their MAP and log posterior exactly.
- `results/v2_sanity.jsonl` and `results/v2_classic.jsonl` (207/240) and every number below are from the code before this merge; the other suites are older still. The full rerun on this code is held for the Zellner-Siow decision.
- With `edit` gone, trees outside the shallow pool are reached only by `deep` and `wrap`; the sampler's reach beyond the pool was not re-examined here.

## Merge of the fast-path branch (commit a1bb059 and after)

- `origin/fast-path` is merged (no conflicts; the fixed-start fits and the Kraft-valid code are kept, `check_v2.py kraft` passes). It brings: a memory fix (the library keeps no columns), an adaptive-depth driver `fast` (chains on leaves + pairwise products first, the full pool only if a deeper state beats the shallow MAP by 3 nats, early stop when chains agree), product screening against residuals for p > 12, and the report tables moved to `report_v2.py`. Headline code: `graph_eml.py` 361 + `bench_unified.py` 139 = 500 lines.
- Before (e5f0fe6) -> after, same data:

| suite | recovered | changed MAPs | median s | peak RSS per process |
|---|---|---|---|---|
| sanity (80) | 80 -> 80 | 0 | 16.2 -> 8.2 | 0.46 GB after |
| classic (240) | 206 -> 207 | 2, both to a higher log posterior | 15.7 -> 16.0 | 0.47 GB after |
| odd-term extrapolation (16, p = 10, N = 1000) | 10 -> 16 | - | 116 -> 31 (max 914 -> 328) | 0.80 -> 0.34 GB |

- Odd-term: the three regressions reported against the pre-merge code are gone (`lin + x1 x2 x3`, `x1^2 x2 - x3`, `ln(x1) x2`: 0/6 -> 6/6; extrapolation R2 0.46-0.95 -> 1.00). Rows: `results/v2_odd.jsonl`, before: `results/v2_odd_e5f0fe6.jsonl`.
- The classic gain is one competitive-inhibition run (now 2/6).
- Sanity and classic rows in `results/` are from the merged code. Wide, linreg, autofe, single, ode and the check files are still from b0301de (full rerun held).
- Tables and figure: `python report_v2.py` (was `python bench_unified.py report`).

## Two scoring bugs found by the sampler-check branch, fixed (commit after c0bf407)

- **(A) The target depended on the visit history.** A structure's constants were fitted once, from whatever start the proposing move supplied, and cached; the same structure could score differently by several nats in another run order. Now every structure is fitted from 4 fixed starts (its grid variants ranked by correlation with the response; copies of a repeated tree offset by 4 ranks), the best is kept, and constants passed by moves are ignored. `check_v2.py kraft` asserts that two models visiting four constant-bearing structures in different orders, with different passed constants, give identical log posteriors.
- **(B) The code was not a prefix code.** Rational constants, pointers and the exp top were outside the normalisation. Now: per node, leaves 3/4 + pointers <= 1/2 + operators, normalised (2.11 bits per symbol instead of 1.94); a constant is free (probability 3/4, 0.42 bits) or rational (1/4, then `rat_bits`, whose sum over all reduced fractions is 0.94 <= the 1.061 used); top is 4/5 : 1/5. The check gives a per-node sum of 0.9967.
- Before -> after on the same data: sanity 80/80 -> 80/80 (exact roots 80, no spurious term); classic 206 -> 206/240 with 26 runs changing MAP structure and 4 changing outcome (gained: one competitive-inhibition run, the first ever, and one logistic; lost: one Hill n=3 and the Haldane run that was recovered only by a search miss). Median time 10.7 -> 15.7 s on classic, 8.4 -> 16.2 s on sanity: four fits per structure with constants.
- **Only sanity and classic were rerun with these fixes.** The wide, linreg, autofe, single, ode rows, the mixcheck / kernelcheck files and both score-gap files are from the previous code (b0301de). The summary table below therefore mixes two code versions; a full rerun is held until the Zellner-Siow decision.
- Headline code: `graph_eml.py` 322 + `bench_unified.py` 178 = 500 lines.

## Two diagnoses asked for by the coordinator (no code change)

- **Poisson suite** (simulator `bench_poisson.py` on branch `poisson`, 8 truths x N in {100, 1000} x 3 seeds; `results/v2_gap_poisson.jsonl`). Exact recovery 21/48 (6/24 at N = 100, 15/24 at N = 1000). Of the 27 misses the reported MAP scores at or above the true graph in 26: 13 where the truth also fits worse (lower evidence), 13 where the truth fits at least as well but costs more bits (11 of them at N = 100). One search miss, by 0.19 nats. Michaelis-Menten: the MAP beats the truth by 3-6 nats at N = 100 and 0.8-1.5 at N = 1000. Hill n=2: `exp: inv(x1)` beats the truth by 4-8 nats at N = 100; its mean goes to 0 as x -> 0, as the true mean does, but far faster, which gives the mu ~ 0 test predictions. p = 50 at N = 100: the 3-input truth loses by 1.3-7.3 nats to a 1- or 2-input graph although it fits better by 3-10 nats (each leaf costs 8.6 bits + 1/2 log N). No likelihood or link bug found.
- **"Rank guard rejects exp(c x) + x"** (autofe branch, lin+exp at N = 200, SNR 2). Reproduced on 12 seeds with this branch's simulator: at the true rate the design is well conditioned (singular value ratio 3e-3, guard at 1e-5). In 6 of 12 seeds the optimiser started at the true rate ends at c ~ -0.1 with ratio ~ 1e-6 and coefficients of order 100: the exp term has collapsed onto the linear term, and the guard rejects that fit. In 11 of 12 seeds the linear-only graph has higher evidence than the best non-degenerate fit of the true structure (by 0.2-5 nats); in the other the truth is ahead by 0.2 nats before the prior, which costs it more than that. So the guard removes a degenerate optimum, not a usable one; left unchanged.

## Not done / limits

- Lean export of the recovered graphs (`to_lean_json` of the old harness) was not ported; the report gives a sympy equation per run only. Success criterion 1's "Lean-certified" part is therefore not shown for v2.
- Prediction-interval coverage was not measured, only constants. Coverage on `single` is not reported (its data are an affine map of the target).
- Poisson noise has no benchmark here. The Laplace evidence is one local optimum per structure (two starts); multimodal constants can be under-scored.
- Not fast for p >= 100: each MH step refits the full design. A rank-1 exact update for constant-free states would remove most of the 30-90 s.
- The old graph model's timings and recoveries are from `results/unified_*.jsonl` on this branch's starting commit; the graph-model branch's own final report may differ.
