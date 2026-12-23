# Graph model v2: one posterior over EML graphs (branch graph-v2)

Code: `graph_eml.py` (401 lines, model + sampler) and `bench_unified.py` (99 lines: sanity, classic, linreg drivers): 500 lines for the headline path. Other suites: `bench_suites.py` (wide, autofe, single, ode), `bench_fast.py odd`. `report_v2.py` makes the tables and figure, `check_v2.py` holds the checks.
Results: `results/v2_*.jsonl`, all from one run on the code of merge commit fbadc8b, 4 processes, OMP_NUM_THREADS=1. Figure: `figures/v2_recovery.png`. Reproduce: `SHARD=k/4 python DRIVER SUITE > out.jsonl`, then `python report_v2.py`. The Poisson rows used `bench_poisson.py` from branch `poisson` (not on this branch).

![recovery](../figures/v2_recovery.png)

The specialized bars use each pipeline's own runs: single = 13 targets x 3 seeds, ode = 8 equations. Linreg has no specialized bar: the support sampler was removed from this branch (it is the informed move restricted to leaves); at fa6b1a6 it recovered the exact support in 50/60 runs and cannot represent interactions.

## Verdict (full rerun of every suite on the current code, merge commit fbadc8b)

- **Classic: 212/240. Macro pipeline 211, old graph model 110.** The single posterior now matches the specialized pipeline on its own suite. Remaining misses: Planck 0/6, Bateman 0/6, relativistic 1/6, Haldane 1/6, Hill n=3 4/6, logistic 4/6, competitive inhibition 4/6 (macro: 0, 0, 0, 2, 6, 5, 0). Median 20.4 s per run against 31.4 s.
- Wide: 95/108 (96 with the domain rule). Enumeration 92, old graph 76. 6x slower than enumeration (19.8 s vs 3.2 s).
- Sanity: 80/80, exact roots 80/80, no spurious term.
- Linear regimes: 51/60, median 2.9 s (p = 1000: 15 s). All N = 2000 regimes recovered except one seed at p = 250 (one false positive), with and without the interaction. p > n: 10/10 without interaction, 3/5 at p = 500 and 0/5 at p = 1000 with it.
- Odd-term extrapolation: 15/16. ODE 8/8. Autofe: 18/21 on the old 21-run stub; **125/200 on a stratified subset of the autofe branch's 800-run grid** (81/100 at SNR 10, 44/100 at SNR 2; lin+exp 0/20). The full grid would have taken about 4 hours and was not run.
- Single-variable: 9/19. Still well below the EML-tree SVI on its own targets (29/39 over 13 targets x 3 seeds); 9 of the 10 misses are random pure-EML trees.
- Poisson: 18/48 exact (6/24 at N = 100, 12/24 at N = 1000), down from 21/48 before the merge. The three lost runs are search misses of the `fast` driver's first phase (truth ahead by 14-44 nats; a full run recovers all three). On the earlier code 26 of 27 misses were score decisions.
- Error bars: 90% Laplace intervals cover the noiseless-refit constants 95.8% (classic, 547), 97.1% (wide, 210), 88.7% (sanity, 380).
- Chains agree in 0.65 (classic), 0.64 (wide), 0.47 (single) of chain-runs; 0.91-0.97 on sanity, linreg, ode. Mixing on the nonlinear suites is the weakest part.
- Peak memory per process 0.4-3.5 GB (largest on odd-term).
- Not in this run, by decision: Zellner-Siow prior on g and exact constant codes.

| suite | v2, generating noise | v2, domain rule | old graph model | specialized pipeline | v2 s/run (median) | old s | specialized s | chains agree | MAP mass | 90% interval coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| sanity | 80/80 | 80/80 | 80/80 | - | 9.1 | 1.6 |  - | 0.91 | 0.97 | 0.887 (380) |
| linreg | 51/60 | = | - | - | 2.9 | - | - | 0.97 | 0.97 | - |
| classic | 212/240 | 209/240 | 110/240 | macro grammar: 211/240 | 20.4 | 38.0 |  31.4 | 0.65 | 0.89 | 0.958 (547) |
| wide | 95/108 | 96/108 | 76/108 | enumeration: 92/108 | 19.8 | 40.0 |  3.2 | 0.64 | 0.95 | 0.971 (210) |
| autofe | 18/21 | 18/21 | 17/21 | - | 19.8 | 6.7 |  - | 0.77 | 0.98 | 1.000 (72) |
| single | 9/19 | 9/19 | 7/19 | EML tree SVI, depth 4 (13 targets x 3 seeds): 29/39 | 10.6 | 16.1 |  8.2 | 0.47 | 0.89 | - |
| ode | 8/8 | 8/8 | 8/8 | wide EML + Fourier unit: 7/8 | 5.9 | 11.8 | - | 0.94 | 0.98 | 1.000 (20) |

- `domain rule`: when y > 0 the model is also run with the other of Normal / LogNormal and the higher log marginal likelihood is kept. `chains agree`: fraction of chains whose modal structure in the second half equals the reported MAP. `MAP mass`: among scored structures, so an upper bound. It is a **share among the equations found**, not a probability: see notes/final_stage.md.
- Old and specialized seconds are from their own earlier runs; treat ratios below 2 as ties.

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

## Inference on the current code (free; the target is never changed)

- Pool: leaves + shallow trees from the same node types, priced by the same `bits`, constants on a grid; screened per run.
- Driver `fast`: chains on leaves + pairwise products first; the full pool and all moves only if a deeper state beats the shallow MAP by 3 nats; a stage stops early once the chains agree for 10 sweeps.
- Moves, all MH on the exact evidence: informed add / delete / swap (rank-1 updates, Barker weights), block moves between 1-2 roots and a pair, `wrap` (unary node or exp top), `deep` (context swap around a sub-subtree, from the deep-search branch). The subtree-regrow move and the two independence proposals of earlier versions are gone.
- Every structure is fitted from 4 fixed starts, so its score does not depend on the order of visits.

## Numeric checks (rerun on the current code)

- check13 (truth vs the old graph model's MAP, Normal noise): allometric +6.67, Michaelis-Menten +9.42, Arrhenius +9.81 nats.
- kraft: per-node symbol sum 0.9967 <= 1, top sum 1; the same structures visited in two orders give identical log posteriors.
- mixcheck (8 cold chains, visit frequency vs posterior mass of the 6 top structures): shares agree to 0.017 (linear) and 0.047 (Michaelis-Menten, N = 40); raw frequencies differ by up to 0.133 on the second, i.e. chains still spend long stretches outside the top structures.
- kernelcheck (empirical proposal ratios, both directions): passes for informed, block and wrap (12 state pairs). It produced no test pair for `deep` from its start state; `deep` is covered by the fast-path branch's `deepcheck` in `check_v2.py`, which I did not run.

## Results by suite (current code)

| linreg regime | p | N | v2 exact | tp / k | fp | interaction found | v2 test R2 | oracle R2 | v2 s | lasso exact | lasso fp | lasso s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p100 | 100 | 2000 | 5/5 | 5.0 / 5 | 0.0 | - | 0.990 | 0.990 | 2 | 0/5 | 16.4 | 0.0 |
| p250 | 250 | 2000 | 4/5 | 12.0 / 12 | 0.2 | - | 0.990 | 0.990 | 4 | 0/5 | 36.0 | 0.1 |
| p500 | 500 | 2000 | 5/5 | 25.0 / 25 | 0.0 | - | 0.990 | 0.990 | 5 | 0/5 | 52.0 | 0.1 |
| p1000 | 1000 | 2000 | 5/5 | 50.0 / 50 | 0.0 | - | 0.990 | 0.990 | 15 | 0/5 | 121.4 | 0.5 |
| p100_int | 100 | 2000 | 5/5 | 5.0 / 5 | 0.0 | 5 | 0.990 | 0.776 | 2 | 0/5 | 11.0 | 0.0 |
| p250_int | 250 | 2000 | 4/5 | 12.0 / 12 | 0.2 | 5 | 0.990 | 0.896 | 4 | 0/5 | 30.8 | 0.1 |
| p500_int | 500 | 2000 | 5/5 | 25.0 / 25 | 0.0 | 5 | 0.990 | 0.942 | 5 | 0/5 | 51.8 | 0.2 |
| p1000_int | 1000 | 2000 | 5/5 | 50.0 / 50 | 0.0 | 5 | 0.990 | 0.967 | 15 | 0/5 | 115.8 | 0.8 |
| p500_n50 | 500 | 50 | 5/5 | 5.0 / 5 | 0.0 | - | 0.988 | 0.988 | 1 | 0/5 | 34.2 | 0.0 |
| p1000_n50 | 1000 | 50 | 5/5 | 5.0 / 5 | 0.0 | - | 0.989 | 0.989 | 2 | 0/5 | 31.4 | 0.1 |
| p500_n50_int | 500 | 50 | 3/5 | 3.4 / 5 | 0.0 | 3 | 0.685 | 0.736 | 2 | 0/5 | 9.0 | 0.1 |
| p1000_n50_int | 1000 | 50 | 0/5 | 0.4 / 5 | 0.0 | 0 | 0.059 | 0.724 | 1 | 0/5 | 18.0 | 0.1 |

| sanity case | passed | exact roots | spurious terms | domain rule noise | max abs(coef - OLS) / OLS sd | max se / OLS se | s |
|---|---|---|---|---|---|---|---|
| lin p=3 sparse | 10/10 | 10/10 | 0 | normal | 3.5e-14 | 1.000 | 16.1 |
| lin p=3 dense | 10/10 | 10/10 | 0 | normal | 5.9e-14 | 1.000 | 16.5 |
| lin p=5 sparse | 10/10 | 10/10 | 0 | normal | 2.4e-14 | 1.000 | 8.5 |
| lin p=5 dense | 10/10 | 10/10 | 0 | normal | 4.4e-14 | 1.000 | 8.5 |
| lin p=10 sparse | 10/10 | 10/10 | 0 | normal | 3.3e-14 | 1.000 | 8.6 |
| lin p=10 dense | 10/10 | 10/10 | 0 | normal | 5.8e-14 | 1.000 | 7.5 |
| allometric p=1 | 10/10 | 10/10 | 0 | lognormal | 1.9e-13 | 1.000 | 6.6 |
| powlaw2 p=2 | 10/10 | 10/10 | 0 | lognormal | 1.9e-13 | 1.000 | 17.1 |

| classic target | p | v2 | v2 rule | old graph | macro | v2 s | macro s | v2 MAP (seed 0, 1% noise) |
|---|---|---|---|---|---|---|---|---|
| gravity G m1 m2/r^2 | 3 | 6/6 | 6/6 | 5/6 | 6/6 | 42 | 65 | `div(mul(x1, x2), sq(x3))` |
| Coulomb q1 q2/(4 pi eps r^2) | 4 | 6/6 | 6/6 | 2/6 | 6/6 | 58 | 72 | `exp: ln(mul(div(x2, x3), x1)) + ln(x4)` |
| kinetic m v^2/2 | 2 | 6/6 | 5/6 | 6/6 | 6/6 | 17 | 30 | `mul(sq(x2), x1)` |
| potential m g h | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 11 | 31 | `mul(x1, x2)` |
| grav. potential G M m/r | 3 | 6/6 | 6/6 | 6/6 | 6/6 | 20 | 37 | `mul(div(x2, x3), x1)` |
| Kepler T = 2pi sqrt(a^3/(G M)) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 20 | 32 | `exp: ln(x1) + ln(x2)` |
| pendulum 2pi sqrt(L/g) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 14 | 29 | `sqrt(div(x1, x2))` |
| ideal gas n R T/V | 3 | 6/6 | 6/6 | 6/6 | 6/6 | 23 | 29 | `mul(div(x2, x3), x1)` |
| Snell n2 = n1 sin t1/sin t2 | 3 | 6/6 | 6/6 | 3/6 | 6/6 | 33 | 40 | `mul(div(sin(x2), sin(x3)), x1)` |
| relativistic m0/sqrt(1-v^2/c^2) | 3 | 1/6 | 1/6 | 0/6 | 0/6 | 31 | 47 | `exp: ln(sub(1, sq(div(x2, x3)))) + ln(x1)` |
| Gaussian exp(-x^2/2) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 14 | 14 | `exp: sq(x1)` |
| I.6.2 normal(th; sig) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 40 | 68 | `exp: ln(x2) + sq(div(x1, x2))` |
| Doppler f0 c/(c - v) | 3 | 6/6 | 6/6 | 5/6 | 6/6 | 35 | 36 | `div(mul(x1, x3), sub(x2, x3))` |
| centripetal m v^2/r | 3 | 6/6 | 4/6 | 4/6 | 6/6 | 37 | 39 | `mul(mul(div(x2, x3), x1), x2)` |
| spring k x^2/2 | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 17 | 23 | `mul(sq(x2), x1)` |
| projectile v^2 sin(2 th)/g | 3 | 6/6 | 6/6 | 3/6 | 6/6 | 38 | 44 | `mul(div(sin(c*x2), x3), sq(x1))` |
| Stefan-Boltzmann 5.67 A T^4 | 2 | 6/6 | 6/6 | 4/6 | 6/6 | 29 | 32 | `exp: ln(x1) + ln(x2)` |
| Lorentz q (E + v B) | 4 | 6/6 | 6/6 | 6/6 | 6/6 | 37 | 51 | `mul(mul(x3, x4), x1) + mul(x1, x2)` |
| sin x | 1 | 6/6 | 6/6 | 6/6 | 6/6 | 9 | 11 | `sin(x1)` |
| oscillator A cos(1.5 t) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 24 | 66 | `mul(cos(c*x2), x1)` |
| damped exp(-0.3 t) cos(2 t) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 41 | 57 | `mul(cos(c*x1), exp(c*x1))` |
| x^2 + y^2 | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 18 | 25 | `add(sq(x1), sq(x2))` |
| distance sqrt(x^2 + y^2) | 2 | 6/6 | 6/6 | 0/6 | 6/6 | 18 | 25 | `exp: ln(add(sq(x1), sq(x2)))` |
| Planck nu^3/(exp(nu/T) - 1) | 2 | 0/6 | 0/6 | 0/6 | 0/6 | 35 | 58 | `exp: div(x1, x2) + ln(x1) + ln(x2)` |
| Michaelis-Menten 2 S/(0.5 + S) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 6 | 17 | `inv((c + x1))` |
| Hill n=2 1.5 S^2/(1 + S^2) | 1 | 6/6 | 6/6 | 4/6 | 6/6 | 10 | 16 | `inv((c + sq(x1)))` |
| Hill n=3 S^3/(1.2^3 + S^3) | 1 | 4/6 | 4/6 | 0/6 | 6/6 | 20 | 19 | `inv((c + cube(x1)))` |
| Monod 0.8 S/(2 + S) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 8 | 13 | `inv((c + x1))` |
| logistic 10/(1 + 9 exp(-0.8 t)) | 1 | 4/6 | 4/6 | 0/6 | 5/6 | 10 | 24 | `inv((c + exp(c*x1)))` |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 13 | 27 | `exp: exp(c*x1)` |
| allometric 3.4 M^0.75 | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 9 | 14 | `exp: ln(x1)` |
| Arrhenius 5 exp(-4/T) | 1 | 6/6 | 6/6 | 0/6 | 6/6 | 9 | 16 | `exp: inv(x1)` |
| Q10 2 * 2.3^((T-20)/10) | 1 | 6/6 | 6/6 | 3/6 | 6/6 | 6 | 16 | `exp: x1` |
| half-life N0 2^(-t/tau) | 3 | 6/6 | 6/6 | 0/6 | 6/6 | 54 | 68 | `exp: div(x2, x3) + ln(x1)` |
| competitive inhib. 2 S/(0.5(1 + I/0.3) + S) | 2 | 4/6 | 4/6 | 0/6 | 0/6 | 31 | 46 | `inv((c + div((c + x2), x1)))` |
| Lineweaver-Burk 1/v = 0.25/S + 0.5 | 1 | 6/6 | 6/6 | 6/6 | 6/6 | 6 | 18 | `inv(x1)` |
| Haldane 2 S/(0.5 + S + S^2/3) | 1 | 1/6 | 1/6 | 0/6 | 2/6 | 14 | 25 | `inv((c + add(inv(x1), c*x1)))` |
| Henderson-Hasselbalch 4.76 + log10(A/HA) | 2 | 6/6 | 6/6 | 6/6 | 6/6 | 13 | 27 | `ln(div(x1, x2))` |
| Nernst 0.0862 T ln(Co/Ci) | 3 | 6/6 | 6/6 | 5/6 | 6/6 | 27 | 34 | `exp: ln(ln(div(x2, x3))) + ln(x1)` |
| Bateman 5(exp(-0.2 t) - exp(-1.5 t)) | 1 | 0/6 | 0/6 | 0/6 | 0/6 | 20 | 37 | `exp: cos(ln(x1)) + ln(x1) + x1` |

| wide target | v2 | v2 rule | old graph | enumeration |
|---|---|---|---|---|
| x^2 | 6/6 | 6/6 | 6/6 | 6/6 |
| x^3 | 6/6 | 6/6 | 6/6 | 6/6 |
| sqrt(x) | 6/6 | 6/6 | 6/6 | 6/6 |
| Kepler 2 a^1.5 | 6/6 | 6/6 | 6/6 | 6/6 |
| Arrhenius 3 exp(-2/T) | 6/6 | 6/6 | 0/6 | 6/6 |
| Gaussian exp(-x^2/2) | 4/6 | 4/6 | 3/6 | 5/6 |
| sin(x) | 6/6 | 6/6 | 6/6 | 0/6 |
| x*y | 6/6 | 6/6 | 6/6 | 6/6 |
| x/y | 6/6 | 6/6 | 6/6 | 6/6 |
| KE m v^2/2 | 6/6 | 6/6 | 6/6 | 5/6 |
| I.6.2 normal(th; sig) | 3/6 | 3/6 | 3/6 | 4/6 |
| gravity G m1 m2/r^2 | 6/6 | 6/6 | 6/6 | 6/6 |
| ideal gas P V/T | 6/6 | 6/6 | 6/6 | 6/6 |
| KE+PE m v^2/2 + m g h | 6/6 | 6/6 | 1/6 | 6/6 |
| I.10.7 m0/sqrt(1-v^2/c^2) | 1/6 | 2/6 | 0/6 | 0/6 |
| I.12.2 Coulomb q1 q2/(4 pi eps r^2) | 3/6 | 3/6 | 3/6 | 6/6 |
| I.34.8 q v B/p | 6/6 | 6/6 | 6/6 | 6/6 |
| I.13.12 G m1 m2 (1/r2 - 1/r1) | 6/6 | 6/6 | 0/6 | 6/6 |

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
| T5d (10 nodes) | 0/1 | 0/1 | `inv(ln(x1)) + inv((c + exp(c*inv(ln(x1)))))` |
| e-ln(x) | 1/1 | 1/1 | `ln(x1)` |
| exp(exp(x)) | 1/1 | 0/1 | `exp(exp(x1))` |
| exp(-exp(x)) | 1/1 | 0/1 | `exp(sub(1, exp(x1)))` |
| T5a (10 nodes) | 0/1 | 0/1 | `sqrt((c + x1)) + x1` |
| T5e (13 nodes) | 0/1 | 0/1 | `inv((c + exp(c*ln(x1))))` |
| exp(x)-ln(x) | 1/1 | 1/1 | `exp(x1) + ln(x1)` |
| ln(x) | 1/1 | 1/1 | `ln(x1)` |
| T4a (7 nodes) | 0/1 | 0/1 | `exp(x1) + inv(exp(x1))` |
| T5b (11 nodes) | 0/1 | 0/1 | `inv(x1) + ln((c + sq(sq(x1)))) + sq(x1) + x1` |
| T5f (13 nodes) | 0/1 | 0/1 | `exp: cos(cube(x1)) + ln((c + sin(c*x1))) + sq(exp(x1))` |
| x | 1/1 | 1/1 | `x1` |
| exp(-x) | 1/1 | 1/1 | `inv(exp(x1))` |
| T4b (8 nodes) | 0/1 | 0/1 | `ln(x1) + sq(x1) + x1` |
| T5c (9 nodes) | 0/1 | 0/1 | `exp: exp(c*cos(4*x1)) + exp(sin(x1)) + sin(c*x1) + sqrt(x1)` |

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

| odd-term truth (p = 10, N = 1000) | recovered | extrapolation R2 (min) | s (max) |
|---|---|---|---|
| lin+1.5x1x2 | 2/2 | 1.00 | 14 |
| x1/x2+x3 | 2/2 | 0.99 | 21 |
| ln(x1)*x2 | 2/2 | 1.00 | 52 |
| x1x2/x3^2 | 2/2 | 1.00 | 210 |
| lin+x1x2x3 | 2/2 | 1.00 | 130 |
| exp(.5x1)+x2x3 | 1/2 | 0.99 | 34 |
| x1^2*x2-x3 | 2/2 | 1.00 | 402 |
| 3lin+2inter | 2/2 | 1.00 | 14 |

Poisson suite (simulator from branch `poisson`, 3 seeds per cell, exact recovery):

| truth | N = 100 | N = 1000 |
|---|---|---|
| exp1 | 1/3 | 2/3 |
| exp2 | 1/3 | 2/3 |
| inter | 1/3 | 3/3 |
| mm | 0/3 | 0/3 |
| hill2 | 0/3 | 1/3 |
| linoff | 3/3 | 3/3 |
| sp50a | 0/3 | 1/3 |
| sp50b | 0/3 | 0/3 |

## Autofe grid, 200-run stratified subset (`results/v2_autofe200.jsonl`)

Simulator and harness from branch `autofe` (`bench_autofe.py`, `v2_autofe.py`; 10 truths x p in {5, 10} x N in {200, 1000} x SNR in {10, 2}). The full 800-run grid was started and stopped: after 27 minutes it had 170 runs and was slowing to about 3 runs per minute (about 4 hours in total). The subset is seeds 0-2 for the p = 5 cells and seeds 0-1 for the p = 10 cells, 20 runs per truth. Exact = the MAP structure refits the noiseless test mean.

| truth | exact | SNR 10 | SNR 2 | N=200 | N=1000 | median R2 | median s |
|---|---|---|---|---|---|---|---|
| linear | 19/20 | 10/10 | 9/10 | 10/10 | 9/10 | 0.9995 | 8 |
| lin+x1x2 | 13/20 | 10/10 | 3/10 | 5/10 | 8/10 | 0.9995 | 17 |
| lin+x3/x4 | 19/20 | 10/10 | 9/10 | 9/10 | 10/10 | 0.9993 | 58 |
| lin+exp | 0/20 | 0/10 | 0/10 | 0/10 | 0/10 | 0.9982 | 16 |
| lin+ln | 12/20 | 8/10 | 4/10 | 6/10 | 6/10 | 0.9986 | 35 |
| single-exp | 6/20 | 6/10 | 0/10 | 1/10 | 5/10 | 0.9994 | 21 |
| poisson-size | 11/20 | 7/10 | 4/10 | 6/10 | 5/10 | 0.9972 | 60 |
| gravity | 14/20 | 10/10 | 4/10 | 6/10 | 8/10 | 0.9997 | 97 |
| control | 20/20 | 10/10 | 10/10 | 10/10 | 10/10 | 0.9997 | 9 |
| single-exp-sat | 11/20 | 10/10 | 1/10 | 5/10 | 6/10 | 0.9990 | 21 |

- **125/200 exact**: 81/100 at SNR 10, 44/100 at SNR 2. Median 22 s per run. Prediction is good everywhere (median R2 >= 0.997), so most misses are near-equivalent structures.
- lin+exp is 0/20 at every setting, including SNR 10 and N = 1000. Not diagnosed here; the autofe branch's score-gap on earlier code found the truth losing on evidence and bits to one-variable surrogates (ln, cube, sqrt).
- The control (pure linear, no special term) is 20/20: no invented special terms.

## Why Poisson fell from 21/48 to 18/48 (`results/v2_poisson_lost.jsonl`)

- Three runs were lost, all p = 50, N = 1000: sp50a seed 2, sp50b seeds 1 and 2. In each the true graph (exp top, three leaves) outscores the reported MAP, by 27.3, 13.6 and 44.2 nats: **search misses**.
- Cause: the `fast` driver. Its first phase (leaves + pairwise products, informed moves only, one temperature, early stop when the chains agree) stopped at `exp: mul(x1, x2) + x1 + x3`, `exp: mul(x22, x8) + x39` and `exp: x39 + x8`, and no deeper state beat those by 3 nats, so the second phase never ran. A full run (`graph_eml.run`, all moves, two temperatures, 40 sweeps) on the same data returns the truth in all three, with or without the `deep` move. `deep` plays no part.
- The truth here is itself in the first phase's space, so this is the early stop and the single temperature, not the depth truncation.

# History (earlier code versions; numbers in these sections are not the current ones)

## Reproducibility and review budget

- All rows in `results/v2_{sanity,linreg,classic,wide,autofe,single,ode}.jsonl` and the check files come from one code version (commit b0301de for the code, results in the commits after it). Runs are deterministic given (target, seed, noise): at fa6b1a6 a complete rerun reproduced the MAP in 536 of 536 runs.
- fa6b1a6 fixes one bug found by the deep-search branch: two copies of a free-constant tree reached without given constants started at the same value and scored -inf. Copies now start at different grid variants (up to 6 tries). Bateman's two exponentials then score 401.9 from a cold start; no benchmark row changed.
- Line counts: `graph_eml.py` 321 + `bench_unified.py` 178 = **499 lines** for model, scoring, driver and plot. `check_v2.py` (58) is outside that path. `linreg_mcmc.py` was deleted.
- Requested by the coordinator and **not done**: Zellner-Siow prior on g and BMA prediction intervals; exact constant codes (`codes.py`); a diagnosis of the Poisson suite run by another session (22/48 there); the regression check on three odd-term extrapolation cases (that harness is not on this branch); the new autofe simulator (this suite uses the 21-run stub). Deep moves and the DiscreteHMCGibbs cross-check were reassigned to other sessions.
- The constant intervals reported here are flat-prior Laplace intervals (s^2 (J'J)^-1), not g-prior intervals.

## Second fast-path merge (commit fbadc8b)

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
- The Laplace evidence is the best of 4 fixed starts per structure; multimodal constants can still be under-scored.
- Chain agreement on the nonlinear suites is 0.47-0.65, so the reported MAP is not always the chains' modal structure.
- The old graph model's timings and recoveries are from `results/unified_*.jsonl` on this branch's starting commit; the graph-model branch's own final report may differ.
