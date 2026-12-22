"""Baseline grid: every (suite, method) cell missing from the comparison heatmap. Reference packages (PySR, SISSO++, susieR, BoomSpikeSlab) +
Operon, BMS, gplearn, macro grammar; linear Bayesian / lasso baselines on odd and autofe; Poisson baselines on poisson.
usage: python bl_grid.py run K/N >> results/blgrid_K.jsonl   (worker K of N; resumable: skips keys found in results/blgrid_*.jsonl)
       python bl_grid.py table > notes/bl_grid_tables.md
Exact = all floats of the returned expression refit (Levenberg-Marquardt) to the noiseless mean on the suite's check set, max rel. error < tol
(wide 1e-8, others 1e-6, as bench_suites), and every float except a top-level intercept matters (scaling it by 1+1e-4 moves the mean). Macro: its own refit (bench_classic.run_macro).
r2 = test R^2 against the noiseless mean (odd: in-distribution Xi; r2_ext on the extrapolation box Xe)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, glob, itertools, numpy as np, sympy as sp
from scipy.optimize import least_squares
os.environ.setdefault("BMS_DIR", "/tmp/claude-0/s/641783059367/scratchpad/ext/bms_orig")
import baselines_fm as F
SR = ["pysr", "operon", "bms", "sissopp", "gplearn", "macro"]; LIN = ["boom", "susier_Lp", "ss", "susier_pairs", "lasso"]; POIS = ["pysr_pois", "skl", "glm_pairs"]
METHODS = dict(wide=SR, single=SR, ode=SR, autofe=SR + LIN, odd=SR + LIN, poisson=POIS)

# ---------------------------------------------------------------- suites (same data as bench_suites / bench_odd / bench_poisson)
def keys(suite):
    import bench_wide as BW, bench_autofe as BA, bench as B, bench_odd as BO, bench_poisson as BP
    return dict(wide=[(f"{n}|{z}", s) for n in BW.T for z in ("rel", "abs") for s in range(3)], autofe=[(t, s) for t in ("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "gravity", "single-exp") for s in range(3)],
                single=[(n, 0) for n in B.TARGETS if isinstance(n, str)], ode=[(f"{n}|{i}", 0) for n, v in ODES().items() for i in range(len(v[0]))],
                odd=[(t, s) for t in BO.TRUTHS for s in range(2)], poisson=[(f"{n}|{N}", s) for n in BP.T for N in (100, 1000) for s in range(3)])[suite]

def ODES(): import bench_suites as BS; return BS.ODES

def data(suite, case, seed):  # -> X, y, Xc, fc (exactness check set), Xt, ft (test set), tol, extra test sets
    if suite == "wide":
        import bench_wide as BW; n, z = case.split("|"); X, y, Xg, fg = BW.data(n, z, seed); return X, y, Xg, fg, Xg, fg, 1e-8, {}
    if suite == "autofe":
        import bench_autofe as BA; X, y, Xt, ft, _, _, _ = BA.sim(case, 5, 1000, 10, seed); return X, y, Xt, ft, Xt, ft, 1e-6, {}
    if suite == "single":
        import bench as B; f, _ = B.TARGETS[case]; rng = np.random.default_rng(seed); xv = rng.uniform(B.LO, B.HI, B.N); fx = f(xv); y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N)
        Xg = np.linspace(B.LO, B.HI, 1000)[:, None]; fg = 1 + 2 * (f(Xg[:, 0]) - fx.mean()) / fx.std(); return xv[:, None], y, Xg, fg, Xg, fg, 1e-6, {}  # mean of y (bench_suites checks f itself; affine-equivalent for refit floats)
    if suite == "ode":
        from scipy.integrate import solve_ivp
        from scipy.signal import savgol_filter as sg
        name, i = case.split("|"); i = int(i); sn, rhs, z0, z1, T = ODES()[name]; syms = sp.symbols(sn, real=True); Fn = sp.lambdify(syms, [sp.sympify(r, locals=dict(zip(sn, syms))) for r in rhs]); t = np.linspace(0, T, 1000)
        sim = lambda z: solve_ivp(lambda _, z: Fn(*z), t[[0, -1]], z, t_eval=t, rtol=1e-9, atol=1e-9).y.T
        Z = sim(z0); Zn = Z + .01 * Z.std(0) * np.random.default_rng(0).standard_normal(Z.shape)
        Zs, dZ = sg(Zn, 31, 3, axis=0)[15:-15:10], sg(Zn, 31, 3, deriv=1, delta=t[1], axis=0)[15:-15:10]; Xg = np.r_[Z, sim(z1)][::5]; fg = np.array([Fn(*z) for z in Xg], float)[:, i]
        return Zs, dZ[:, i], Xg, fg, Xg, fg, 1e-6, {}
    if suite == "odd":
        import bench_odd as BO; d = BO.sim(case, seed); return d["X"], d["y"], d["Xg"], d["fg"], d["Xi"], d["fi"], 1e-6, dict(ext=(d["Xe"], d["fe"]))
    import bench_poisson as BP; n, N = case.split("|"); X, y, Xt, yt, mut = BP.sim(n, int(N), seed); return X, y, Xt, mut, Xt, mut, 1e-6, {}

# ---------------------------------------------------------------- methods: (sympy expression in F.SYM(p), predict) or macro's own dict
def m_bms(X, y):  # F.m_bms for p <= 5; p = 10 (odd): no nv10 prior file, the nv12/np12 prior is used (documented deviation)
    if X.shape[1] <= 5: return F.m_bms(X, y, budget=120)
    sys.path[:0] = [F.BMS_DIR, F.BMS_DIR + "/Prior"]; from bms import BMS, available_priors; import pandas as pd
    p = X.shape[1]; cols = [f"x{j + 1}" for j in range(p)]; pf = [q[3] for q in available_priors(F.BMS_DIR + "/Prior") if q[:2] == (12, 12)][0]
    b = BMS(pd.DataFrame(X, columns=cols), pd.Series(y), variables=cols, npar=12, prior_par=pf, seed=0, quiet=True); b.sample(max_time=120, quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]
    e = sp.sympify(t.pr(show_pow=True), locals={c: s for c, s in zip(cols, F.SYM(p))} | {k: sp.Float(v) for k, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=lambda a: sp.gamma(a + 1)))
    return e, lambda Xt: np.asarray(t.predict(pd.DataFrame(Xt, columns=cols)), float)

def m_gplearn(X, y):  # bench_classic.run_gplearn settings (as the classic gplearn column)
    import bench_classic as BC; p = X.shape[1]; r = BC.run_gplearn(X, y, X, y); e = sp.sympify(r["expr"], locals={f"X{j}": s for j, s in enumerate(F.SYM(p))}); return e, F.lam(e, p)

def m_macro(X, y):
    import macro_eml as M; d = M.posterior(X, y)[0]; return d, lambda Xt: np.real(M.mean(d["cols"], d["z"], d["link"], Xt))

def pairs(X): ia, ib = np.triu_indices(X.shape[1], 1); return np.c_[X, X[:, ia] * X[:, ib]], [(a,) for a in range(X.shape[1])] + list(zip(ia, ib))
def linexpr(c, terms, a, p):  # a + sum c_k prod x_terms
    xs = F.SYM(p); e = sp.Float(a) + sum(sp.Float(ck) * sp.Mul(*[xs[j] for j in t]) for ck, t in zip(c, terms) if ck != 0); return e, F.lam(e, p)
def m_lin(m, X, y, seed):
    import bl_ref; p = X.shape[1]; A, terms = pairs(X) if m in ("susier_pairs", "lasso") else (X, [(j,) for j in range(p)])
    if m == "ss": c = F.spike_slab(X, y, seed)[0]
    elif m == "lasso": from sklearn.linear_model import LassoCV; c = LassoCV(cv=5, n_jobs=1, random_state=seed).fit(A, y).coef_
    else: S, cs = bl_ref.fit("susier_Lp" if m == "susier_pairs" else m, A, y); c = np.zeros(A.shape[1]); c[S] = cs
    return linexpr(c, terms, np.mean(y - A @ c), p)

def m_pois(m, X, y):
    p = X.shape[1]; xs = F.SYM(p)
    if m == "pysr_pois":  # PySR with the Poisson deviance of the mean as custom elementwise loss (>= 0, needed by PySR's model selection), else as F.m_pysr
        from pysr import PySRRegressor; names = [f"x{j + 1}" for j in range(p)]
        r = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square"], maxsize=30, niterations=10**6, timeout_in_seconds=120, parallelism="serial", deterministic=True,
                          random_state=0, verbosity=0, progress=False, elementwise_loss="loss(mu, y) = mu > 0 ? 2 * ((y > 0 ? y * log(y / mu) : zero(y)) - (y - mu)) : typeof(mu)(1e10)").fit(X, y, variable_names=names)
        return r.sympy().subs(dict(zip(sp.symbols(names), xs))), lambda Xt: r.predict(Xt)
    from sklearn.linear_model import PoissonRegressor; from sklearn.model_selection import GridSearchCV; import statsmodels.api as sm
    A, terms = pairs(X) if m == "glm_pairs" else (X, [(j,) for j in range(p)])
    if m == "glm_pairs" and A.shape[1] < len(y) // 4: g = sm.GLM(y, sm.add_constant(A), family=sm.families.Poisson()).fit(); a, c = g.params[0], g.params[1:]  # p = 3: unpenalized MLE
    else: cv = GridSearchCV(PoissonRegressor(max_iter=2000), {"alpha": np.logspace(-6, 1, 8)}, cv=5, scoring="neg_mean_poisson_deviance").fit(A, y); a, c = cv.best_estimator_.intercept_, cv.best_estimator_.coef_  # bench_poisson sklearn / p = 50 pairs
    e = sp.exp(linexpr(c, terms, a, p)[0]); return e, F.lam(e, p)

def fit(m, X, y, seed):
    if m in LIN: return m_lin(m, X, y, seed)
    if m in POIS: return m_pois(m, X, y)
    return dict(pysr=F.m_pysr, operon=F.m_operon, bms=m_bms, sissopp=F.m_sissopp, gplearn=m_gplearn, macro=m_macro)[m](X, y)

# ---------------------------------------------------------------- exactness, R^2
def exact(e, Xc, fc, tol):
    p = Xc.shape[1]; k = sorted(e.atoms(sp.Float), key=str)
    if len(k) >= len(fc): return False  # more free constants than check points (poisson p = 50 pair GLMs): not identifiable, not exact
    cs = sp.symbols(f"k0:{len(k) + 1}"); g = sp.lambdify([cs, F.SYM(p)], e.subs(dict(zip(k, cs))), ["scipy", "numpy"])
    mu = lambda z: np.broadcast_to(np.asarray(g(list(z) + [0], list(Xc.T)), float), fc.shape); z = np.array([float(c) for c in k]); rms = lambda a: np.sqrt(np.mean(a ** 2))
    with np.errstate(all="ignore"):
        if len(k) and np.isfinite(mu(z)).all(): z = least_squares(lambda z: mu(z) - fc, z, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=5000).x
        m = mu(z); ok = bool(np.isfinite(m).all() and np.abs(m - fc).max() < tol * np.abs(fc).max())
        top = {a for a in sp.Add.make_args(e) if isinstance(a, sp.Float)}  # a free intercept is allowed (as in bench_unified.check)
        for i in [i for i in range(len(k) * ok) if k[i] not in top]: zz = z.copy(); zz[i] *= 1 + 1e-4; ok = ok and bool(rms(mu(zz) - m) > 1e-10 * rms(fc))
    return ok

def macro_exact(d, Xc, fc, tol):
    import macro_eml as M; mu, term, _ = M.refit(d, Xc, fc); return bool(np.isfinite(mu).all() and np.abs(mu - fc).max() < tol * np.abs(fc).max() and term > 1e-6)

def r2(f, Xt, ft):
    with np.errstate(all="ignore"): pr = np.asarray(f(Xt), float)
    return float(1 - np.mean((pr - ft) ** 2) / np.var(ft)) if np.isfinite(pr).all() else float("nan")

def job(suite, case, seed, m):
    X, y, Xc, fc, Xt, ft, tol, ext = data(suite, case, seed); t = time.time(); e, f = fit(m, X, y, seed); secs = time.time() - t
    ok = macro_exact(e, Xc, fc, tol) if m == "macro" else exact(e, Xc, fc, tol); expr = F_macro(e) if m == "macro" else str(e)
    return dict(suite=suite, case=case, seed=seed, method=m, exact=int(ok), r2=r2(f, Xt, ft), secs=round(secs, 1), expr=expr[:300], **{f"r2_{k}": r2(f, *v) for k, v in ext.items()})
def F_macro(d): import macro_eml as M; return M.formula(d)

def run(shard):
    k, n = map(int, shard.split("/")); done = {(r["suite"], r["case"], r["seed"], r["method"]) for fn in glob.glob("results/blgrid_*.jsonl") for r in map(json.loads, open(fn))}
    jobs = [(s, c, sd, m) for m in SR + LIN + POIS for s in METHODS if m in METHODS[s] for c, sd in keys(s)]  # grouped by method: PySR's Julia stays warm
    only = os.environ.get("ONLY", "").split(",")  # ONLY=m1,m2 restricts the worker to these methods (macro needs 4-20 GB: run it alone)
    for j in [j for i, j in enumerate(jobs) if i % n == k and j not in done and (only == [""] or j[3] in only)]: print(json.dumps(job(*j)), flush=True)


def table():  # markdown: per suite, rows = cases (seeds pooled), cell = exact/runs and median test R^2; last row = suite total and median secs
    import pandas as pd
    D = pd.DataFrame([json.loads(l) for fn in sorted(glob.glob("results/blgrid_*.jsonl")) for l in open(fn)]).drop_duplicates(["suite", "case", "seed", "method"])
    for s, d in D.groupby("suite", sort=False):
        ms = [m for m in METHODS[s] if m in set(d.method)]; print(f"\n### {s}\n\n| case | " + " | ".join(ms) + " |\n|---|" + "---|" * len(ms))
        cell = lambda g: f"{g.exact.sum()}/{len(g)}, {g.r2.median():.3f}" + (f" / {g.r2_ext.median():.3f}" if s == "odd" else "")  # odd: in-distribution / extrapolation R^2
        for c, g in d.groupby("case", sort=False): print(f"| {c} | " + " | ".join(cell(g[g.method == m]) if (g.method == m).any() else "–" for m in ms) + " |")
        print("| **total** | " + " | ".join(f"**{cell(d[d.method == m])}**, {d[d.method == m].secs.median():.0f} s" for m in ms) + " |")

if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2])
    else: globals()[sys.argv[1]]()
