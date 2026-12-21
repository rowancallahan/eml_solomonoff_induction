"""Symbolic-regression baselines (Operon, BMS 120 s, gplearn, SINDy, SISSO-style) on the suites that had none: single-variable (bench.py),
ODE / PDE right-hand sides (bench_unified.ode, pde_ode.pde), and Operon + BMS on the wide suite (bench_wide).
usage: python fm_sr.py ode|single|wide|all [METHODS]   -> appends to results/fm_ode.jsonl, fm_single.jsonl, fm_wide.jsonl (resumes)
Recovery (as in bench_unified.check / bench_classic.refit_sympy): every float of the returned formula is refit (LM) to the noiseless
target on a fresh grid; recovered = max|err| < tol max|f| (1e-6 single/ODE/PDE, 1e-8 wide). BMS_DIR = checkout of machine-scientist."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, re, json, time, itertools, multiprocessing as mp, numpy as np, sympy as sp
from scipy.optimize import least_squares
from baselines_fm import m_operon, m_bms, m_sisso, SYM, lam
OUT = dict(ode="results/fm_ode.jsonl", single="results/fm_single.jsonl", wide="results/fm_wide.jsonl")
ODES = {  # as bench_unified.ODES (same systems, SG w=31 cubic, stride 10, 1% noise)
    "exp decay": (["x"], ["-0.7*x"], [2.], [8.], 5), "logistic": (["x"], ["1.3*x - 0.13*x**2"], [.5], [15.], 8),
    "damped oscillator": (["x", "v"], ["v", "-4*x - 0.3*v"], [2., 0.], [-1., 3.], 10),
    "Lotka-Volterra": (["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [.5, 1.5], 15), "pendulum": (["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8)}
PDES = ["heat", "Fisher-KPP", "Burgers"]

def m_gplearn(X, y, seed=0):  # function set of bench_classic.run_gplearn
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function
    pexp = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1)
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", pexp), random_state=seed, n_jobs=1).fit(X, y)
    xs = SYM(X.shape[1]); ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: sp.Integer(1) if b == 0 else a / b,
        sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.Integer(0) if a == 0 else sp.log(sp.Abs(a)), sin=sp.sin, cos=sp.cos,
        inv=lambda a: sp.Integer(1) if a == 0 else 1 / a, exp=sp.exp, **{f"X{j}": s for j, s in enumerate(xs)})
    e = sp.sympify(eval(str(m._program), {"__builtins__": {}}, ops)); return e, lambda Xt: m.predict(Xt)

def m_sindy(X, y, fourier=False):  # pde_ode.fit_sindy: STLSQ threshold .05, alpha 1e-5, polynomial degree 3 (pendulum: degree 1 + Fourier)
    import pysindy as ps
    p = X.shape[1]; names = [f"x{j + 1}" for j in range(p)]
    lib = (ps.PolynomialLibrary(degree=1) + ps.FourierLibrary(n_frequencies=2) if fourier else ps.PolynomialLibrary(degree=3)).fit(X); Th = np.asarray(lib.transform(X))
    c = ps.STLSQ(threshold=.05, alpha=1e-5).fit(Th, y[:, None]).coef_[0]; loc = dict(zip(names, SYM(p)), sin=sp.sin, cos=sp.cos)
    fix = lambda n: re.sub(r"(\d) (x\d)", r"\1*\2", n).replace(" ", "*").replace("^", "**")
    e = sum((sp.Float(ci) * sp.sympify(fix(n), locals=loc) for ci, n in zip(c, lib.get_feature_names(names)) if ci), sp.Integer(0))
    return e, lambda Xt: np.asarray(lib.transform(Xt)) @ c

def m_operon_bic(X, y, seed=0):  # same Operon run as baselines_fm.m_operon, but the Pareto-front member with the lowest BIC (m_operon returns model_, which is the shortest-ish)
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,constant,variable", objectives=["r2", "length"],
                          max_length=30, optimizer_iterations=10, max_evaluations=500000, max_time=60, n_threads=1, random_state=seed).fit(X, y)
    m = min(o.pareto_front_, key=lambda m: m["bayesian_information_criterion"]); p = X.shape[1]
    loc = {f"X{j + 1}": s for j, s in enumerate(SYM(p))} | dict(sqrt=sp.sqrt, log=sp.log, exp=sp.exp)
    return sp.sympify(o.get_model_string(m["tree"], 12), locals=loc), lambda Xt: o.evaluate_model(m["tree"], Xt)

METH = dict(operon_bic=m_operon_bic, operon=m_operon, bms=m_bms, sisso=m_sisso, gplearn=m_gplearn, sindy=m_sindy, sindy_fourier=lambda X, y: m_sindy(X, y, True))

def refit(e, p, Xg, fg, tol):  # all floats free, LM on the noiseless target: (recovered, max rel. error, smallest additive term's sd / sd(f), smallest |constant|)
    k = sorted(e.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(k) + 1}"); T = e.subs(dict(zip(k, cs))); xs = SYM(p)
    g = sp.lambdify([cs, xs], T, ["scipy", "numpy"]); VT = [t for t in sp.Add.make_args(T) if t.free_symbols & set(xs)]; gt = [sp.lambdify([cs, xs], t, ["scipy", "numpy"]) for t in VT]
    used = [i for i, c in enumerate(cs[:-1]) if any(c in t.free_symbols for t in VT)]  # constants inside variable-dependent terms (the intercept is free)
    with np.errstate(all="ignore"):
        res = lambda z: np.broadcast_to(np.asarray(g(list(z) + [0], list(Xg.T)), float), fg.shape) - fg
        k0 = np.array([float(c) for c in k]); z = least_squares(res, k0, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=5000).x if len(k) and np.isfinite(res(k0)).all() else k0
        err = np.abs(res(z)).max() / np.abs(fg).max()
        term = min([np.std(np.broadcast_to(np.asarray(t(list(z) + [0], list(Xg.T)), float), fg.shape)) for t in gt], default=0.) / np.std(fg)
    zmin = float(np.abs(z[used]).min()) if len(used) else np.inf  # a constant refit to ~0 switches its subtree off: also spurious (bench_unified.check: |th| > 1e-8)
    return bool(np.isfinite(err) and err < tol and term > 1e-6 and zmin > 1e-6), float(err) if np.isfinite(err) else None, float(term) if np.isfinite(term) else None, zmin

# ---------------------------------------------------------------- data
def data_single(name, seed):  # bench_unified.single
    import bench as B
    f, D = B.TARGETS[name]; rng = np.random.default_rng(seed); x = rng.uniform(B.LO, B.HI, B.N); fx = f(x)
    y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N); Xg = np.linspace(B.LO, B.HI, 1000)
    return x[:, None], y, Xg[:, None], 1 + 2 * (f(Xg) - fx.mean()) / fx.std()

def data_ode(name, i, seed, noise=.01):  # bench_unified.ode; seed 0 = the draw used for our method
    from scipy.integrate import solve_ivp
    from scipy.signal import savgol_filter as sg
    sn, rhs, z0, z1, T = ODES[name]; syms = sp.symbols(sn, real=True); F = sp.lambdify(syms, [sp.sympify(r, locals=dict(zip(sn, syms))) for r in rhs]); t = np.linspace(0, T, 1000)
    sim = lambda z: solve_ivp(lambda _, z: F(*z), t[[0, -1]], z, t_eval=t, rtol=1e-9, atol=1e-9).y.T
    Z = sim(z0); Zn = Z + noise * Z.std(0) * np.random.default_rng(seed).standard_normal(Z.shape)
    Zs, dZ = sg(Zn, 31, 3, axis=0)[15:-15:10], sg(Zn, 31, 3, deriv=1, delta=t[1], axis=0)[15:-15:10]; Xg = np.r_[Z, sim(z1)][::5]
    return Zs, dZ[:, i], Xg, np.array([F(*z) for z in Xg], float)[:, i]

def data_pde(name, seed=0, noise=.01, npts=2000):  # pde_ode.pde (identity form): noisy SG features -> 2000 random rows; grid = clean spectral features at the same rows
    import pde_ode as P, scipy.io as sio
    from scipy.integrate import solve_ivp
    if name == "heat":
        x = np.linspace(0, 2 * np.pi, 128, endpoint=False); t = np.linspace(0, 4, 81); c = {1: 1., 3: .5, 5: .3}
        U = 1 + sum(a * np.exp(-.37 * m ** 2 * t)[:, None] * np.sin(m * x)[None] for m, a in c.items()); rhs, nd, ttrain = "0.37*u_xx", 2, 1.
    elif name == "Fisher-KPP":
        x = np.linspace(0, 60, 256, endpoint=False); t = np.linspace(0, 20, 101); k = P.kgrid(256, 60); u0 = .6 * np.exp(-(x - 15) ** 2) + .4 * np.exp(-(x - 40) ** 2 / 4) + 1e-3
        U = solve_ivp(lambda _, u: .5 * P.spec(u, k, 2) + u * (1 - u), t[[0, -1]], u0, t_eval=t, method="BDF", rtol=1e-8, atol=1e-10).y.T; rhs, nd, ttrain = "0.5*u_xx + u - u**2", 2, 6.
    else:
        d = sio.loadmat("data/pdefind/burgers.mat"); x, t, U = d["x"].ravel(), d["t"].ravel(), np.real(d["usol"]).T; rhs, nd, ttrain = "-u*u_x + 0.1*u_xx", 3, 4.
    names = ["u", "u_x", "u_xx", "u_xxx"][:nd + 1]; syms = sp.symbols(names, real=True); lamf = sp.lambdify(syms, sp.sympify(rhs, locals=dict(zip(names, syms))))
    rng = np.random.default_rng(seed); k = P.kgrid(len(x), len(x) * (x[1] - x[0])); Un = U + noise * U.std() * rng.standard_normal(U.shape)
    G, ut = P.features(Un, k, x[1] - x[0], t[1] - t[0], True, nd); Gc, _ = P.features(U, k, x[1] - x[0], t[1] - t[0], False, nd)
    it = np.flatnonzero(t <= ttrain)[5:-5]; sx = 8
    G, ut, Gc = G[it, ::sx].reshape(-1, nd + 1), ut[it, ::sx].ravel(), Gc[it, ::sx].reshape(-1, nd + 1)
    idx = rng.choice(len(ut), min(npts, len(ut)), replace=False); return G[idx], ut[idx], Gc[idx], lamf(*Gc[idx].T) + 0 * Gc[idx, 0]

# ---------------------------------------------------------------- jobs
def job(a):
    suite, m, name, seed, extra = a; t0 = time.time()
    if suite == "single": X, y, Xg, fg = data_single(name, seed); tol = 1e-6; tgt = dict(target=name)
    elif suite == "ode": X, y, Xg, fg = data_ode(name, extra, seed); tol = 1e-6; tgt = dict(target=f"{name}: d{ODES[name][0][extra]}/dt = {ODES[name][1][extra]}", system=name)
    elif suite == "pde": X, y, Xg, fg = data_pde(name, seed); tol = 1e-6; tgt = dict(target=f"PDE {name}", system=name)
    else:
        import bench_wide as BW; X, y, Xg, fg = BW.data(name, extra, seed); tol = 1e-8; tgt = dict(target=name, noise=extra)
    fn = METH[m]; e, f = fn(X, y, seed) if m in ("operon", "operon_bic", "gplearn") else fn(X, y); secs = time.time() - t0
    rec, err, term, zmin = refit(e, X.shape[1], Xg, fg, tol)
    with np.errstate(all="ignore"): pr = np.asarray(f(Xg), float); r2 = float(1 - np.mean((pr - fg) ** 2) / np.var(fg))
    return json.dumps(dict(suite=suite, **tgt, method=m, seed=seed, recovered=rec, refit_err=err, min_term=term, min_const=zmin if np.isfinite(zmin) else None, r2_grid=r2 if np.isfinite(r2) else None, secs=round(secs, 1), expr=str(e)[:400]))

def jobs(which, methods):
    import bench_wide as BW, bench as B
    J = []
    if which in ("ode", "all"):
        J += [("ode", m, n, s, i) for s in range(3) for n, v in ODES.items() for i in range(len(v[0])) for m in methods["ode"] if m != "sindy_fourier" or n == "pendulum"]
        J += [("pde", m, n, 0, None) for n in PDES for m in methods["ode"] if m != "sindy_fourier"]
    if which in ("single", "all"): J += [("single", m, n, s, None) for s in range(3) for n in B.TARGETS if isinstance(n, str) for m in methods["single"]]
    if which in ("wide", "all"): J += [("wide", m, n, s, nz) for m in methods["wide"] for n in BW.T for nz in ("rel", "abs") for s in range(3)]
    return J

def key(r): return (r["suite"], r["method"], r["target"], r["seed"], r.get("noise"))

if __name__ == "__main__":
    which = sys.argv[1]; sel = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    dm = dict(ode=["sisso", "sindy", "sindy_fourier", "gplearn", "operon", "operon_bic", "bms"], single=["sisso", "gplearn", "operon", "operon_bic", "bms"], wide=["operon", "operon_bic", "bms"])
    J = jobs(which, {k: [m for m in v if sel is None or m in sel] for k, v in dm.items()}); files = {"ode": OUT["ode"], "pde": OUT["ode"], "single": OUT["single"], "wide": OUT["wide"]}
    done = {}
    for f in set(files.values()):
        if os.path.exists(f): done[f] = {key(json.loads(l)) for l in open(f)}
    def k_of(a):
        suite, m, name, seed, extra = a
        tg = name if suite in ("single", "wide") else (f"PDE {name}" if suite == "pde" else f"{name}: d{ODES[name][0][extra]}/dt = {ODES[name][1][extra]}")
        return (suite, m, tg, seed, extra if suite == "wide" else None)
    J = [a for a in J if k_of(a) not in done.get(files[a[0]], set())]; print(len(J), "jobs", flush=True)
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for line in pool.imap_unordered(job, J):
            r = json.loads(line); open(files[r["suite"]], "a").write(line + "\n"); print(r["suite"], r["method"], r["target"], r["seed"], r["recovered"], r["secs"], flush=True)
