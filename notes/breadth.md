# Breadth benchmark: does the method handle a broader range of equations than PySR and Operon?

Branch `breadth` (from speed 0de6748). This file and `breadth_eqs.py` were committed BEFORE any fit. Branch holdout-next was not read.

## Protocol (fixed here)
- 12 classes x 4 equations x 2 seeds = 96 data sets, seeds 960,000-960,095 (inside the reserved 960,000-960,199). `breadth_eqs.data(id, s)`.
- Equations: textbook forms with source (table below). Constants marked * in the source column are illustrative round values; nothing was chosen by running any method.
- N alternates 200 / 1000 over the data sets. Inputs uniform on the box. Noise: Normal, sd = 5% of sd(f); class 11: Poisson with the law scaled to mean count 50;
  class 12: lognormal, sigma = .05. Class 10: the real inputs plus 50 irrelevant inputs U(.5, 3).
- Held-out: 2000 in-range points; 2000 extrapolation points as grid_mae.py (inputs the truth uses from [hi, hi + .4 (hi - lo)]).
- Methods: ours at 0de6748 (later branch `combined`); PySR (sin / cos; default pick and pysr_pick.py); Operon (operon_pick.py); BMS. Picks from grid-audit.
  600 reference-host seconds (host factor as grid_v2.py), 8 GB, one thread each. Ours gets the noise family of the class (normal / poisson / lognormal), as in the other suites.
- Score per class: strict and lenient recovery (rule of the grid-audit audit), relative squared and absolute error in range and in extrapolation, equation length.
  Main number: in how many of the 12 classes a method recovers at least half of its 8 data sets. Reported per class: whether each method can express the truth at all.

## Expectations, written before any run
- Expect PySR or Operon to win: class 5 periodic (free frequency and phase inside cos; a product of exp and cos), class 7 nested (Fermi function, log(1 + exp(.)), Antoine),
  and probably class 9 two laws (r^-12 - r^-6, two exponentials with different rates: two nonlinear constants each).
- Expect ours to win: class 10 (50 irrelevant inputs), class 11 (counts: the baselines fit squared error), class 12 (multiplicative noise).
- No expectation: classes 1-4, 6, 8.
- Expressibility: PySR and Operon ({+, -, *, /, exp, log, sqrt, square, sin, cos, constants}, size <= 30) can write all 48 (real exponents as exp(c log x) or sqrt / square chains).
  Ours: to be checked per equation before the fits by building the truth as a graph and scoring it (no search); reported with the results. BMS: its operator set is read from its runner then.

## Equations
| class | id | truth (numpy) | real inputs of p | noise | source |
|---|---|---|---|---|---|
| products and ratios | P1_coulomb | `8.99*x1*x2/x3**2` | 3 of 3 | normal | Halliday, Resnick, Walker, Fundamentals of Physics, ch. 21: F = k q1 q2 / r^2 |
| products and ratios | P2_ideal_gas | `8.314*x1*x2/x3` | 3 of 3 | normal | HRW ch. 19: p = n R T / V |
| products and ratios | P3_joule | `x1**2/x2` | 2 of 2 | normal | HRW ch. 26: P = V^2 / R |
| products and ratios | P4_reynolds | `x1*x2*x3/x4` | 4 of 4 | normal | White, Fluid Mechanics, ch. 1: Re = rho v L / mu |
| low polynomials | Q1_kinematics | `x1*x2 + 0.5*x3*x2**2` | 3 of 3 | normal | HRW ch. 2: s = v0 t + a t^2 / 2 |
| low polynomials | Q2_virial | `1 - 0.5*x1 + 0.3*x1**2` | 1 of 1 | normal | Atkins, Physical Chemistry, ch. 1: virial equation Z = 1 + B rho + C rho^2 (*B, C) |
| low polynomials | Q3_mech_energy | `0.5*x1*x2**2 + 9.81*x1*x3` | 3 of 3 | normal | HRW ch. 8: E = m v^2 / 2 + m g h |
| low polynomials | Q4_bernoulli | `x1 + 0.5*x2*x3**2 + 9.81*x2*x4` | 4 of 4 | normal | White ch. 3: p + rho v^2 / 2 + rho g h |
| real exponents | R1_kleiber | `3.4*x1**0.75` | 1 of 1 | normal | Schmidt-Nielsen, Scaling: Why is Animal Size so Important?: B = a M^(3/4) |
| real exponents | R2_manning | `x2**(2/3)*sqrt(x3)/x1` | 3 of 3 | normal | Chow, Open-Channel Hydraulics: V = R^(2/3) S^(1/2) / n (n rescaled) |
| real exponents | R3_adiabatic | `x1*(x2/x3)**1.4` | 3 of 3 | normal | HRW ch. 19: p2 = p1 (V1 / V2)^gamma, gamma = 1.4 |
| real exponents | R4_cobb_douglas | `1.2*x1**0.3*x2**0.7` | 2 of 2 | normal | Varian, Intermediate Microeconomics: Y = A K^a L^(1-a) (*A, a) |
| exponentials and logs | E1_decay | `x1*exp(-0.35*x2)` | 2 of 2 | normal | HRW ch. 42: N = N0 exp(-lambda t) (*lambda) |
| exponentials and logs | E2_cooling | `x1 + (x2 - x1)*exp(-0.4*x3)` | 3 of 3 | normal | Incropera et al., Fundamentals of Heat and Mass Transfer, ch. 5 (lumped capacitance): T = Ta + (T0 - Ta) exp(-k t) (*k) |
| exponentials and logs | E3_rocket | `x1*log(x2/x3)` | 3 of 3 | normal | Sutton, Rocket Propulsion Elements: dv = ve ln(m0 / m1) |
| exponentials and logs | E4_henderson | `x1 + log(x2/x3)/2.302585092994046` | 3 of 3 | normal | Atkins: pH = pKa + log10([A-] / [HA]) |
| periodic | S1_shm | `x1*cos(2.3*x2 + 0.4)` | 2 of 2 | normal | HRW ch. 15: x = A cos(omega t + phi) (*omega, phi) |
| periodic | S2_range | `x1**2*sin(2*x2)/9.81` | 2 of 2 | normal | HRW ch. 4: R = v^2 sin(2 theta) / g |
| periodic | S3_damped | `x1*exp(-0.3*x2)*cos(2.0*x2)` | 2 of 2 | normal | Taylor, Classical Mechanics, ch. 5: x = A exp(-beta t) cos(omega t) (*beta, omega) |
| periodic | S4_malus | `x1*cos(x2)**2` | 2 of 2 | normal | Hecht, Optics, ch. 8: I = I0 cos^2 theta |
| saturating / rational | H1_michaelis | `x1*x2/(1.3 + x2)` | 2 of 2 | normal | Berg, Tymoczko, Stryer, Biochemistry, ch. 8: v = Vmax S / (Km + S) (*Km) |
| saturating / rational | H2_hill | `x2*x1**2/(2.25 + x1**2)` | 2 of 2 | normal | Berg et al., ch. 7: Hill equation, n = 2 (*K = 1.5) |
| saturating / rational | H3_parallel | `x1*x2/(x1 + x2)` | 2 of 2 | normal | HRW ch. 27: R = R1 R2 / (R1 + R2) |
| saturating / rational | H4_haldane | `1.8*x1/(0.8 + x1 + x1**2/4.0)` | 1 of 1 | normal | Shuler, Kargi, Bioprocess Engineering, ch. 6: mu = mu_max S / (Ks + S + S^2 / Ki) (*constants) |
| nested | N1_arrhenius | `x1*exp(-x2/(8.314e-3*x3))` | 3 of 3 | normal | Atkins ch. 20: k = A exp(-Ea / (R T)), Ea in kJ/mol |
| nested | N2_fermi | `1/(1 + exp((x1 - 1.0)/x2))` | 2 of 2 | normal | Kittel, Kroemer, Thermal Physics, ch. 7: f = 1 / (exp((E - mu) / kT) + 1) (*mu = 1) |
| nested | N3_antoine | `10**(8.07131 - 1730.63/(233.426 + x1))` | 1 of 1 | normal | Poling, Prausnitz, O'Connell, The Properties of Gases and Liquids: Antoine equation, water, mmHg, deg C |
| nested | N4_two_level | `-x1*log(1 + exp(-x2/x1))` | 2 of 2 | normal | Kittel, Kroemer ch. 3: F = -kT ln(1 + exp(-Delta / kT)) |
| law plus linear terms | L1_uptake | `x1*x2/(2.0 + x2) + 0.15*x2` | 2 of 2 | normal | Rowland, Tozer, Clinical Pharmacokinetics: saturable plus passive (linear) uptake (*Km, kd) |
| law plus linear terms | L2_van_deemter | `1.5 + 4.0/x1 + 0.6*x1` | 1 of 1 | normal | Skoog, Holler, Crouch, Principles of Instrumental Analysis: H = A + B / u + C u (*A, B, C) |
| law plus linear terms | L3_diode_shunt | `0.05*(exp(2.5*x1) - 1) + 0.4*x1` | 1 of 1 | normal | Sze, Physics of Semiconductor Devices: I = Is (exp(V / n Vt) - 1) + V / Rsh (*rescaled) |
| law plus linear terms | L4_rocket_grav | `x1*log(x2/x3) - 0.00981*x4` | 4 of 4 | normal | Sutton: dv = ve ln(m0 / m1) - g t (km/s, s) |
| two laws added | T1_lennard_jones | `4*x1*((1.0/x2)**12 - (1.0/x2)**6)` | 2 of 2 | normal | Kittel, Introduction to Solid State Physics, ch. 3: U = 4 eps ((s/r)^12 - (s/r)^6) (*s = 1) |
| two laws added | T2_effective_pot | `x1**2/(2*x2**2) - 3.0/x2` | 2 of 2 | normal | Taylor ch. 8: U_eff = l^2 / (2 m r^2) - G M m / r (*m = 1, GMm = 3) |
| two laws added | T3_biexponential | `5.0*exp(-1.2*x1) + 2.0*exp(-0.15*x1)` | 1 of 1 | normal | Gibaldi, Perrier, Pharmacokinetics: two-compartment C = A exp(-alpha t) + B exp(-beta t) (*constants) |
| two laws added | T4_buckingham | `50.0*exp(-3.0*x1) - 1.0/x1**6` | 1 of 1 | normal | Atkins ch. 16 / Buckingham 1938: U = A exp(-B r) - C / r^6 (*constants) |
| 50 irrelevant inputs | W1_gravitation | `6.67*x1*x2/x3**2` | 3 of 53 | normal | HRW ch. 13: F = G m1 m2 / r^2 |
| 50 irrelevant inputs | W2_pendulum | `2*pi*sqrt(x1/x2)` | 2 of 52 | normal | HRW ch. 15: T = 2 pi sqrt(L / g) |
| 50 irrelevant inputs | W3_beer_lambert | `x1*exp(-0.8*x2*x3)` | 3 of 53 | normal | Skoog et al.: I = I0 exp(-eps c l) (*eps) |
| 50 irrelevant inputs | W4_kinetic | `0.5*x1*x2**2` | 2 of 52 | normal | HRW ch. 7: K = m v^2 / 2 |
| counts (Poisson) | C1_decay_counts | `exp(-0.35*x1)` | 1 of 1 | poisson | Knoll, Radiation Detection and Measurement, ch. 3: counts in a window from a decaying source |
| counts (Poisson) | C2_inverse_sq | `1/x1**2` | 1 of 1 | poisson | Knoll ch. 4: count rate ~ 1 / d^2 |
| counts (Poisson) | C3_species_area | `x1**0.25` | 1 of 1 | poisson | Begon, Townsend, Harper, Ecology, ch. 21: S = c A^z (*z) |
| counts (Poisson) | C4_holling2 | `x1/(1 + 0.4*x1)` | 1 of 1 | poisson | Begon et al. ch. 9: Holling type II, prey eaten = a N / (1 + a h N) (*a h) |
| multiplicative noise (lognormal) | M1_stokes | `(2/9)*(x1 - x2)*9.81*x3**2/x4` | 4 of 4 | lognormal | White ch. 7: Stokes settling velocity v = 2 (rho_p - rho_f) g r^2 / (9 mu) |
| multiplicative noise (lognormal) | M2_darcy | `x1*x2*x3**2/(2*9.81*x4)` | 4 of 4 | lognormal | White ch. 6: Darcy-Weisbach h = f L v^2 / (2 g D) |
| multiplicative noise (lognormal) | M3_growth | `x1*exp(0.3*x2)` | 2 of 2 | lognormal | Murray, Mathematical Biology, ch. 1: N = N0 exp(r t) (*r) |
| multiplicative noise (lognormal) | M4_poiseuille | `pi*x1*x2**4/(8*x3*x4)` | 4 of 4 | lognormal | White ch. 6: Q = pi dp r^4 / (8 mu L) |

## Decisions added before the first fit (coordinator)
1. Noise family: our method is NOT told it; it uses bench_unified.fit's own choice (Normal vs LogNormal by evidence when y > 0; it never picks Poisson by itself). `v2_told` (told normal / poisson / lognormal)
   is a side column. PySR gets its Poisson loss on class 11 as in audit_pysr_poisson.py, as a side column (`pysr_pois`) next to the default. On class 12 every method fits y as it is.
2. Recovery rule: audit/audit_cells.py, audit/audit_common.py, notes/grid_audit.md on origin/grid-audit (014e45d). Three disjoint columns right / nearly / right_form; right is the main number.
3. Expressibility check first (`python breadth_run.py express`, truth graphs in breadth_truth.py, no search). An equation a method cannot express stays in and counts as a miss.
   Result for ours: all 48 truths are expressible (refit to the noiseless f, max rel. error < 1e-6): results/breadth_express.jsonl.
4. Budget: 120 reference-host seconds first for all 96, 600 s later.
5. Runner: `python breadth_run.py <method> <seconds>`, resumable, rows results/breadth_<method>_<seconds>.jsonl.
6. Sources are cited from memory, not page-checked: any write-up must say "textbook forms" until someone checks them.
These results are a measurement, not a development set: the method is not changed on their basis.

## Limit matches: a guard tried and reversed, 2026-12-22 (disclosed)
Seen first: Operon on C2_inverse_sq s0, `a - 3.9e6 log(cos(c / x1))`. The constant refit drives c -> 0, where the formula matches 1/x1^2 to 1e-6, so the rule grades it right.
First guard (b74fa1c): right requires that the refit the grader found moves no constant by more than 10x or through 0. REVERSED: on the main grid it also flips 15 rows with the truth's own form,
where a scale only wandered between two constants (auditor). Rule now, the same on both benchmarks, not to be changed again:
- MAIN count `right`: the audit rule with no guard.
- SIDE count `right_bounded` (audit/limit_guard.py, grid-audit e94ab0b): right, and a match still exists with every constant within a factor 10 of its stored value and with its sign (intercept free, 8 starts).
| method (120 s) | right (main) | classes at least half | right_bounded (side) | classes | removed by the side count |
|---|---|---|---|---|---|
| ours (v2) | 72 | 10 | 72 | 10 | none (no constant of ours moved 10x) |
| operon (MDL pick) | 54 | 7 | 53 | 6 | C2_inverse_sq s0 (bounded error 2.7e-6) |
| operon, length rule | 51 | 6 | 51 | 6 | none |
| operon, default model | 41 | 6 | 39 | 6 | P1_coulomb s0, C4_holling2 s1 |
On breadth the first guard and the bounded version flip the same rows. C2_inverse_sq s1 (same log(cos) form, constants already in the limit) is right under both.
Paired, ours vs Operon MDL pick, main count: data sets both 49, ours only 23, Operon only 5, neither 19; by law (48, right of 2 seeds): ours better 15, Operon better 4, equal 29,
mean difference .375 per law, sign-flip test two-sided p = .005. Side count: 48 / 24 / 5 / 19; laws 16 / 4 / 28, p = .003.
