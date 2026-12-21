# Symbolic-regression baselines on the single / ODE-PDE / wide suites (`fm_sr.py`)

Methods (all through `baselines_fm.py`, unedited, except where noted): Operon, BMS (Guimerà, 120 s per fit), gplearn, SISSO-style, SINDy (ODE/PDE only).
Results: `results/fm_single.jsonl`, `fm_ode.jsonl` (ODE + PDE rows), `fm_wide.jsonl`. Tables: `python fm_sr_table.py`. Figure: `figures/fm_sr.png`.

**Data** (identical to what our method sees): single = `bench_unified.single` (x ~ U[0.2, 2], y = 1 + 2 standardised f + N(0, .05²), N = 200, 3 seeds);
ODE = `bench_unified.ode` (1% noise, Savitzky-Golay w=31 cubic, stride 10; seeds 0-2 are three noise draws, seed 0 is the draw our method used);
PDE = `pde_ode.pde` features (heat, Fisher-KPP, Burgers; SG derivatives, 2000 rows, seed 0 only); wide = `bench_wide.data` (rel / abs noise, 3 seeds).

**Recovery** (`fm_sr.refit`; same idea as `bench_unified.check` / `bench_classic.refit_sympy`): every float of the returned formula is refit (Levenberg-Marquardt)
to the noiseless target on a fresh grid; recovered = max error < 1e-6 max|f| (1e-8 for wide), **and** no variable-dependent additive term has a refit sd below 1e-6 sd(f),
**and** no constant inside such a term refits to ~0 (|c| > 1e-6). The last two reject formulas that are exact only because spurious terms or whole subtrees refit to zero
(SINDy's 9-term heat equation, a BMS Burgers formula `... sinh(0.005 x4)` that was exact only at c -> 0). The free intercept is exempt, as in `bench_unified`.

**Settings.** Operon: `baselines_fm.m_operon` (max_length 30, 500k evaluations or 60 s; it stops after ~6 s on these problems). BMS: 120 s, `npar` as in `baselines_fm`.
gplearn: function set of `bench_classic.run_gplearn` (add, sub, mul, div, sqrt, log, sin, cos, inv, exp), defaults otherwise. SINDy: STLSQ, threshold 0.05, alpha 1e-5, polynomial degree 3
(`sindy_fourier`: degree 1 + Fourier(2), pendulum only), as in `pde_ode.fit_sindy`, not tuned. SISSO-style: `baselines_fm.sisso`.
`operon_bic` is my addition: the same Operon run, but the Pareto-front member with the lowest BIC instead of `m_operon`'s `model_`, which is often the shortest model
(on `sqrt(x)` it returns `0.39 x + 0.6` while the front holds `1.35 sqrt(0.55 x)`). It did not help overall (below), so Operon's weakness here is not just model selection.

Numbers are recovered / runs. "ours" = `results/unified_*.jsonl` of the graph model (branch `graph-model`): **one** seed on single, one noise draw on ODE, so its column is much less certain.

## 1. Single-variable (bench.py, 19 targets x 3 seeds)

| target | sisso | gplearn | operon | operon_bic | bms | ours |
|---|---|---|---|---|---|---|
| exp(x) | 2/3 | 0/3 | 3/3 | 2/3 | 3/3 | 1/1 |
| e-ln(x) | 2/3 | 0/3 | 3/3 | 3/3 | 3/3 | 1/1 |
| exp(x)-ln(x) | 2/3 | 0/3 | 0/3 | 3/3 | 0/3 | 1/1 |
| x | 2/3 | 0/3 | 3/3 | 0/3 | 3/3 | 1/1 |
| 1/x | 2/3 | 1/3 | 0/3 | 2/3 | 3/3 | 1/1 |
| exp(exp(x)) | 2/3 | 0/3 | 2/3 | 1/3 | 2/3 | 0/1 |
| ln(x) | 2/3 | 0/3 | 2/3 | 3/3 | 3/3 | 1/1 |
| exp(-x) | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 1/1 |
| ln(e-ln(x)) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| exp(-exp(x)) | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 0/1 |
| T4a (7 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T4b (8 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T4c (9 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5a (10 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5b (11 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5c (9 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5d (10 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5e (13 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| T5f (13 nodes) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/1 |
| **total** | **14/57** | **1/57** | **16/57** | **18/57** | **21/57** | |

## 2. ODE right-hand sides (3 noise draws) and PDEs (1 draw)

| target | sindy | sindy_fourier | sisso | gplearn | operon | operon_bic | bms | ours |
|---|---|---|---|---|---|---|---|---|
| exp decay: dx/dt = -0.7*x | 3/3 | – | 3/3 | 3/3 | 3/3 | 1/3 | 3/3 | 1/1 |
| logistic: dx/dt = 1.3*x - 0.13*x**2 | 3/3 | – | 1/3 | 0/3 | 3/3 | 3/3 | 3/3 | 1/1 |
| damped oscillator: dx/dt = v | 3/3 | – | 1/3 | 3/3 | 3/3 | 0/3 | 3/3 | 1/1 |
| damped oscillator: dv/dt = -4*x - 0.3*v | 3/3 | – | 1/3 | 1/3 | 2/3 | 1/3 | 3/3 | 1/1 |
| Lotka-Volterra: dx/dt = 2/3*x - 4/3*x*y | 1/3 | – | 0/3 | 1/3 | 0/3 | 1/3 | 3/3 | 1/1 |
| Lotka-Volterra: dy/dt = x*y - y | 3/3 | – | 2/3 | 3/3 | 0/3 | 0/3 | 3/3 | 1/1 |
| pendulum: dth/dt = w | 3/3 | 1/3 | 1/3 | 3/3 | 3/3 | 1/3 | 3/3 | 1/1 |
| pendulum: dw/dt = -9.81*sin(th) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 1/1 |
| PDE heat | 0/1 | – | 0/1 | 1/1 | 1/1 | 0/1 | 1/1 | – |
| PDE Fisher-KPP | 0/1 | – | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | – |
| PDE Burgers | 0/1 | – | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | – |
| **total** | **19/27** | **1/6** | **9/27** | **15/27** | **15/27** | **7/27** | **25/27** | |

## 3. Wide suite (18 targets x {rel, abs} x 3 seeds)

| target | operon | operon_bic | bms |
|---|---|---|---|
| x^2 | 6/6 | 6/6 | 6/6 |
| x^3 | 6/6 | 5/6 | 6/6 |
| sqrt(x) | 0/6 | 3/6 | 6/6 |
| Kepler 2 a^1.5 | 0/6 | 4/6 | 6/6 |
| Arrhenius 3 exp(-2/T) | 0/6 | 0/6 | 2/6 |
| Gaussian exp(-x^2/2) | 0/6 | 2/6 | 6/6 |
| sin(x) | 0/6 | 0/6 | 6/6 |
| x*y | 6/6 | 1/6 | 6/6 |
| x/y | 6/6 | 1/6 | 6/6 |
| KE m v^2/2 | 6/6 | 2/6 | 6/6 |
| I.6.2 normal(th; sig) | 0/6 | 3/6 | 0/6 |
| gravity G m1 m2/r^2 | 6/6 | 4/6 | 6/6 |
| ideal gas P V/T | 6/6 | 2/6 | 6/6 |
| KE+PE m v^2/2 + m g h | 5/6 | 5/6 | 6/6 |
| I.10.7 m0/sqrt(1-v^2/c^2) | 0/6 | 0/6 | 0/6 |
| I.12.2 Coulomb q1 q2/(4 pi eps r^2) | 0/6 | 3/6 | 4/6 |
| I.34.8 q v B/p | 6/6 | 2/6 | 5/6 |
| I.13.12 G m1 m2 (1/r2 - 1/r1) | 4/6 | 4/6 | 0/6 |
| **total** | **57/108** | **47/108** | **83/108** |

Our method on the PDEs (`notes/pde_ode.md`, same features, 1 draw): heat ✓, Fisher-KPP ✓ (exact rationals), Burgers clean ✗ (two ~1e-5 extra terms) and 1% noise ✗ (two extra small terms).
Wide, other methods from earlier notes: our enumeration pipeline 92/108, our graph model 76/108, gplearn 40/108.

## Verdict
- **Single-variable: no advantage for our method.** BMS 21/57 (37%), Operon 16/57, SISSO-style 14/57, gplearn 1/57; our graph model 7/19 (37%, one seed). Nobody recovers any target that
  needs more than ~3 EML nodes (T4/T5 trees, `ln(e-ln x)`, `exp(-exp x)`); the baselines also fail `exp(x)-ln(x)` (the graph model gets it). BMS is the strongest baseline and is level with us.
  The baselines solve the "elementary function" targets (exp, ln, x, 1/x, e^-x) that the graph model also solves, and fail the same deep ones. This suite does not separate the methods.
- **ODE / PDE: our method is not better than the baselines.** BMS 25/27, SINDy 19/27 (+ Fourier variant 1/6), gplearn 15/27, Operon 15/27, SISSO 9/27 on the ODE rows (three noise draws);
  ours 8/8 on one draw. BMS recovers `-9.81 sin(th)` 3/3 by having sin in its grammar; every other baseline fails it, as did SINDy-with-polynomials in `pde_ode.md`
  (our graph model recovers it with sin/cos atoms, so on that one equation we are level with BMS). On PDEs only heat is recovered by baselines (gplearn, Operon, BMS); Fisher-KPP and Burgers by none of them.
  We recover heat and Fisher-KPP, so **the PDE rows are where we do win**, on one noise draw. The ODE comparison is one draw against three, and BMS has 120 s per equation.
- **Wide: BMS is ahead of our graph model and behind our enumeration pipeline.** BMS 83/108, Operon 57/108 (`operon_bic` 47/108); ours 76/108 (graph), 92/108 (enumeration), gplearn 40/108.
  BMS fails exactly the targets with a non-trivial constant structure (`I.6.2` normal, relativistic `I.10.7`, `I.13.12`) and half of `Arrhenius`/Coulomb; Operon fails every non-polynomial one
  (sqrt, Kepler 1.5, Gaussian, sin, Arrhenius) because its run ends at a lower-order approximation after ~6 s.
- **Caveats.** (1) Search budgets are unequal: BMS gets 120 s, Operon stops after ~6 s and gplearn ~10 s. A longer Operon run did not change `sqrt(x)` (same front), but I did not tune it.
  (2) My recovery check is the refit criterion with the spurious-term guard; it is the same *kind* of criterion as the other suites but not literally the same code path, so small differences at the margins are possible.
  (3) Symbols are declared positive in `baselines_fm.SYM`; on negative states (ODE/PDE) a sympy simplification such as `sqrt(x²) -> x` could change a formula's meaning (not observed).
  (4) ODE seeds 1-2 are only run for baselines, not for our method.
