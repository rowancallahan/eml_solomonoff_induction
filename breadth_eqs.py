"""Breadth benchmark: 12 classes x 4 textbook equations x 2 seeds = 96 data sets (seeds 960,000-960,095). Written down with sources BEFORE any fit; nothing here was run against any method.
Forms are the textbook's; where a law has material constants they are set to round illustrative values (marked *), inputs are drawn uniformly from the box.
EQ[id] = (class, formula in numpy over x1..xk, box [(lo, hi)] per real input, source).  Class 10 adds 50 irrelevant inputs U(.5, 3) after the real ones.
data(id, s) -> X, y, (Xi, fi), (Xe, fe), meta.  N = 200 or 1000 alternating over the data sets; noise: Normal with sd = 5% of sd(f); class counts: Poisson, f scaled to mean count 50;
class lognormal: y = f exp(.05 e).  Held-out: 2000 in-range points; extrapolation as grid_mae.py (inputs the truth uses drawn from [hi, hi + .4 (hi - lo)], the others in range)."""
import numpy as np
CLASSES = ("products and ratios", "low polynomials", "real exponents", "exponentials and logs", "periodic", "saturating / rational", "nested", "law plus linear terms", "two laws added", "50 irrelevant inputs", "counts (Poisson)", "multiplicative noise (lognormal)")
U = (.5, 3.)
EQ = {
 # 1 products and ratios
 "P1_coulomb":      (0, "8.99*x1*x2/x3**2", [U, U, (.5, 2.)], "Halliday, Resnick, Walker, Fundamentals of Physics, ch. 21: F = k q1 q2 / r^2"),
 "P2_ideal_gas":    (0, "8.314*x1*x2/x3", [U, (250., 400.), (1., 10.)], "HRW ch. 19: p = n R T / V"),
 "P3_joule":        (0, "x1**2/x2", [(1., 12.), (.5, 5.)], "HRW ch. 26: P = V^2 / R"),
 "P4_reynolds":     (0, "x1*x2*x3/x4", [U, U, U, U], "White, Fluid Mechanics, ch. 1: Re = rho v L / mu"),
 # 2 low polynomials
 "Q1_kinematics":   (1, "x1*x2 + 0.5*x3*x2**2", [(0., 5.), (0., 4.), U], "HRW ch. 2: s = v0 t + a t^2 / 2"),
 "Q2_virial":       (1, "1 - 0.5*x1 + 0.3*x1**2", [(0., 3.)], "Atkins, Physical Chemistry, ch. 1: virial equation Z = 1 + B rho + C rho^2 (*B, C)"),
 "Q3_mech_energy":  (1, "0.5*x1*x2**2 + 9.81*x1*x3", [U, (0., 6.), (0., 3.)], "HRW ch. 8: E = m v^2 / 2 + m g h"),
 "Q4_bernoulli":    (1, "x1 + 0.5*x2*x3**2 + 9.81*x2*x4", [(1., 30.), U, (0., 4.), (0., 2.)], "White ch. 3: p + rho v^2 / 2 + rho g h"),
 # 3 powers with real exponents
 "R1_kleiber":      (2, "3.4*x1**0.75", [(.5, 50.)], "Schmidt-Nielsen, Scaling: Why is Animal Size so Important?: B = a M^(3/4)"),
 "R2_manning":      (2, "x2**(2/3)*sqrt(x3)/x1", [(.5, 2.), U, U], "Chow, Open-Channel Hydraulics: V = R^(2/3) S^(1/2) / n (n rescaled)"),
 "R3_adiabatic":    (2, "x1*(x2/x3)**1.4", [U, (1., 4.), (1., 4.)], "HRW ch. 19: p2 = p1 (V1 / V2)^gamma, gamma = 1.4"),
 "R4_cobb_douglas": (2, "1.2*x1**0.3*x2**0.7", [(.5, 10.), (.5, 10.)], "Varian, Intermediate Microeconomics: Y = A K^a L^(1-a) (*A, a)"),
 # 4 exponentials and logs
 "E1_decay":        (3, "x1*exp(-0.35*x2)", [U, (0., 8.)], "HRW ch. 42: N = N0 exp(-lambda t) (*lambda)"),
 "E2_cooling":      (3, "x1 + (x2 - x1)*exp(-0.4*x3)", [(10., 30.), (60., 100.), (0., 6.)], "Incropera et al., Fundamentals of Heat and Mass Transfer, ch. 5 (lumped capacitance): T = Ta + (T0 - Ta) exp(-k t) (*k)"),
 "E3_rocket":       (3, "x1*log(x2/x3)", [(1., 4.), (5., 10.), (1., 4.)], "Sutton, Rocket Propulsion Elements: dv = ve ln(m0 / m1)"),
 "E4_henderson":    (3, "x1 + log(x2/x3)/2.302585092994046", [(3., 9.), U, U], "Atkins: pH = pKa + log10([A-] / [HA])"),
 # 5 periodic
 "S1_shm":          (4, "x1*cos(2.3*x2 + 0.4)", [U, (0., 6.)], "HRW ch. 15: x = A cos(omega t + phi) (*omega, phi)"),
 "S2_range":        (4, "x1**2*sin(2*x2)/9.81", [(5., 20.), (.1, 1.4)], "HRW ch. 4: R = v^2 sin(2 theta) / g"),
 "S3_damped":       (4, "x1*exp(-0.3*x2)*cos(2.0*x2)", [U, (0., 6.)], "Taylor, Classical Mechanics, ch. 5: x = A exp(-beta t) cos(omega t) (*beta, omega)"),
 "S4_malus":        (4, "x1*cos(x2)**2", [U, (0., 3.)], "Hecht, Optics, ch. 8: I = I0 cos^2 theta"),
 # 6 saturating / rational
 "H1_michaelis":    (5, "x1*x2/(1.3 + x2)", [U, (.1, 8.)], "Berg, Tymoczko, Stryer, Biochemistry, ch. 8: v = Vmax S / (Km + S) (*Km)"),
 "H2_hill":         (5, "x2*x1**2/(2.25 + x1**2)", [(.1, 6.), U], "Berg et al., ch. 7: Hill equation, n = 2 (*K = 1.5)"),
 "H3_parallel":     (5, "x1*x2/(x1 + x2)", [(.5, 10.), (.5, 10.)], "HRW ch. 27: R = R1 R2 / (R1 + R2)"),
 "H4_haldane":      (5, "1.8*x1/(0.8 + x1 + x1**2/4.0)", [(.1, 10.)], "Shuler, Kargi, Bioprocess Engineering, ch. 6: mu = mu_max S / (Ks + S + S^2 / Ki) (*constants)"),
 # 7 nested
 "N1_arrhenius":    (6, "x1*exp(-x2/(8.314e-3*x3))", [(1., 5.), (5., 15.), (300., 600.)], "Atkins ch. 20: k = A exp(-Ea / (R T)), Ea in kJ/mol"),
 "N2_fermi":        (6, "1/(1 + exp((x1 - 1.0)/x2))", [(0., 2.), (.05, .5)], "Kittel, Kroemer, Thermal Physics, ch. 7: f = 1 / (exp((E - mu) / kT) + 1) (*mu = 1)"),
 "N3_antoine":      (6, "10**(8.07131 - 1730.63/(233.426 + x1))", [(20., 100.)], "Poling, Prausnitz, O'Connell, The Properties of Gases and Liquids: Antoine equation, water, mmHg, deg C"),
 "N4_two_level":    (6, "-x1*log(1 + exp(-x2/x1))", [(.2, 3.), (.5, 3.)], "Kittel, Kroemer ch. 3: F = -kT ln(1 + exp(-Delta / kT))"),
 # 8 a law plus linear terms
 "L1_uptake":       (7, "x1*x2/(2.0 + x2) + 0.15*x2", [U, (.1, 12.)], "Rowland, Tozer, Clinical Pharmacokinetics: saturable plus passive (linear) uptake (*Km, kd)"),
 "L2_van_deemter":  (7, "1.5 + 4.0/x1 + 0.6*x1", [(.5, 8.)], "Skoog, Holler, Crouch, Principles of Instrumental Analysis: H = A + B / u + C u (*A, B, C)"),
 "L3_diode_shunt":  (7, "0.05*(exp(2.5*x1) - 1) + 0.4*x1", [(0., 1.5)], "Sze, Physics of Semiconductor Devices: I = Is (exp(V / n Vt) - 1) + V / Rsh (*rescaled)"),
 "L4_rocket_grav":  (7, "x1*log(x2/x3) - 0.00981*x4", [(1., 4.), (5., 10.), (1., 4.), (0., 200.)], "Sutton: dv = ve ln(m0 / m1) - g t (km/s, s)"),
 # 9 two different laws added
 "T1_lennard_jones":(8, "4*x1*((1.0/x2)**12 - (1.0/x2)**6)", [(.5, 2.), (.95, 2.)], "Kittel, Introduction to Solid State Physics, ch. 3: U = 4 eps ((s/r)^12 - (s/r)^6) (*s = 1)"),
 "T2_effective_pot":(8, "x1**2/(2*x2**2) - 3.0/x2", [(.5, 2.), (.3, 3.)], "Taylor ch. 8: U_eff = l^2 / (2 m r^2) - G M m / r (*m = 1, GMm = 3)"),
 "T3_biexponential":(8, "5.0*exp(-1.2*x1) + 2.0*exp(-0.15*x1)", [(0., 12.)], "Gibaldi, Perrier, Pharmacokinetics: two-compartment C = A exp(-alpha t) + B exp(-beta t) (*constants)"),
 "T4_buckingham":   (8, "50.0*exp(-3.0*x1) - 1.0/x1**6", [(.8, 3.)], "Atkins ch. 16 / Buckingham 1938: U = A exp(-B r) - C / r^6 (*constants)"),
 # 10 few real terms among 50 irrelevant inputs
 "W1_gravitation":  (9, "6.67*x1*x2/x3**2", [U, U, (.5, 2.)], "HRW ch. 13: F = G m1 m2 / r^2"),
 "W2_pendulum":     (9, "2*pi*sqrt(x1/x2)", [(.2, 3.), (1.6, 25.)], "HRW ch. 15: T = 2 pi sqrt(L / g)"),
 "W3_beer_lambert": (9, "x1*exp(-0.8*x2*x3)", [U, (0., 2.), (0., 2.)], "Skoog et al.: I = I0 exp(-eps c l) (*eps)"),
 "W4_kinetic":      (9, "0.5*x1*x2**2", [U, (0., 6.)], "HRW ch. 7: K = m v^2 / 2"),
 # 11 counts (Poisson; the mean is the law scaled to mean count 50)
 "C1_decay_counts": (10, "exp(-0.35*x1)", [(0., 5.)], "Knoll, Radiation Detection and Measurement, ch. 3: counts in a window from a decaying source"),
 "C2_inverse_sq":   (10, "1/x1**2", [(1., 4.)], "Knoll ch. 4: count rate ~ 1 / d^2"),
 "C3_species_area": (10, "x1**0.25", [(1., 1000.)], "Begon, Townsend, Harper, Ecology, ch. 21: S = c A^z (*z)"),
 "C4_holling2":     (10, "x1/(1 + 0.4*x1)", [(.2, 15.)], "Begon et al. ch. 9: Holling type II, prey eaten = a N / (1 + a h N) (*a h)"),
 # 12 multiplicative noise (lognormal, sigma = .05)
 "M1_stokes":       (11, "(2/9)*(x1 - x2)*9.81*x3**2/x4", [(2., 5.), (.8, 1.2), (.1, 1.), U], "White ch. 7: Stokes settling velocity v = 2 (rho_p - rho_f) g r^2 / (9 mu)"),
 "M2_darcy":        (11, "x1*x2*x3**2/(2*9.81*x4)", [(.01, .05), (1., 50.), (.5, 5.), (.05, .5)], "White ch. 6: Darcy-Weisbach h = f L v^2 / (2 g D)"),
 "M3_growth":       (11, "x1*exp(0.3*x2)", [(1., 5.), (0., 8.)], "Murray, Mathematical Biology, ch. 1: N = N0 exp(r t) (*r)"),
 "M4_poiseuille":   (11, "pi*x1*x2**4/(8*x3*x4)", [(1., 10.), (.2, 1.), U, U], "White ch. 6: Q = pi dp r^4 / (8 mu L)"),
}
IDS = list(EQ); assert len(IDS) == 48 and all(sum(EQ[i][0] == c for i in IDS) == 4 for c in range(12))
F = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos")} | dict(pi=np.pi)
def f(i, X): c, e, box, _ = EQ[i]; return np.asarray(eval(e, {"__builtins__": {}}, F | {f"x{j + 1}": X[:, j] for j in range(len(box))}), float) + 0 * X[:, 0]
def data(i, s):
    c, e, box, src = EQ[i]; k = IDS.index(i); seed = 960_000 + 2 * k + s; assert s in (0, 1) and 960_000 <= seed < 960_200; rng = np.random.default_rng(seed); N = (200, 1000)[(k + s) % 2]
    box = list(box) + [U] * (50 if c == 9 else 0); lo, hi = np.array(box).T; p, r = len(box), len(EQ[i][2]); X, Xi, Xe = (rng.uniform(lo, hi, (n, p)) for n in (N, 2000, 2000))
    Xe[:, :r] = rng.uniform(hi[:r], hi[:r] + .4 * (hi[:r] - lo[:r]), (2000, r)); a = 50 / f(i, Xi).mean() if c == 10 else 1.; g = lambda Z: a * f(i, Z); fx = g(X); assert np.isfinite(fx).all() and np.isfinite(g(Xi)).all() and np.isfinite(g(Xe)).all(), i
    assert c < 10 or fx.min() > 0, i; y = rng.poisson(fx).astype(float) if c == 10 else fx * np.exp(.05 * rng.standard_normal(N)) if c == 11 else fx + .05 * fx.std() * rng.standard_normal(N)
    return X, y, (Xi, g(Xi)), (Xe, g(Xe)), dict(id=i, cls=CLASSES[c], seed=seed, N=N, p=p, real=r, noise=("normal", "poisson", "lognormal")[max(c - 9, 0)], scale=a, truth=e, source=src)
if __name__ == "__main__":  # the list as a table; data shapes only (no fit)
    for i in IDS: X, y, _, _, m = data(i, 0); print(f"| {m['cls']} | {i} | `{m['truth']}` | {m['real']} of {m['p']} | {m['noise']} | {m['source']} |")
