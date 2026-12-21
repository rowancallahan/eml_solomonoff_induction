"""Benchmarks for the single graph model (graph_eml.py) on every earlier suite, plus Lean export.
usage: python bench_unified.py SUITE [names...] > results/unified_SUITE.jsonl
  SUITE in sanity (linear + log-log must-pass), classic (bench_classic), wide (bench_wide), autofe, single (bench.py), deep,
           ablate (move ablation on the deep + a few classic targets), scale (time per sweep vs N, width, p)
Recovery = the MAP structure (constants freed) refit to the noiseless target matches it (each suite's own tolerance) with
no root refitting to ~0: the criterion of the specialized pipeline it is compared with."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np, sympy as sp
from fractions import Fraction
from scipy.optimize import least_squares
from scipy.special import logsumexp
import graph_eml as G, macro_eml as M

def atoms(X, y, pmax=4, keep=600):  # the specialized pipeline's pruned macro library, used as precomputed shallow subgraphs
    if X.shape[1] > pmax: return dict(A=None, bits=(), names=(), spec=[], secs=0.)
    t = time.time(); lib = M.library(X); idx = set()
    for link in ("id", "log"): A, r0 = M.working(lib["Phi"], y, link); idx |= set(M.prune(lib, A, r0, keep=keep).tolist())
    o = sorted(idx, key=lambda i: (lib["bits"][i], i))
    return dict(A=lib["Phi"][:, o].T, bits=lib["bits"][o], names=[M.showcol(lib["cols"][i][0]) for i in o], spec=[lib["cols"][i] for i in o], secs=time.time() - t)

def evaluator(g, st, at):
    """(F(X, th) -> root values (K, n), th0, live constant slots, live atoms) for state st; th = constant slots + atom constants."""
    g.set(st); L = g.live(); a0 = g.nc + g.p
    cs = [(q, k) for q in np.flatnonzero(L) for k in (0, 1) if g.sl[q, k, 0] < g.nc]
    la = sorted({int(v) - a0 for v in [r[0] for r in g.R] + [g.sl[q, k, 0] for q in np.flatnonzero(L) for k in (0, 1)] if a0 <= v < g.S0})
    na = [M.ncol(at["spec"][i][0]) for i in la]; th0 = np.r_[[G.CONSTS[g.sl[q, k, 0]] for q, k in cs], [t for i in la for t in at["spec"][i][1]]]
    op, sl, R = g.op.copy(), g.sl.copy(), list(g.R)
    def F(X, th):
        g.op, g.sl, g.R = op, sl, R; A = np.zeros((g.M, len(X))); j = len(cs)
        for i, n in zip(la, na): A[i] = M.evcol(at["spec"][i][0], X, th[j:j + n]).real; j += n
        return g.roots(g.forward(X, A, {c: th[i] for i, c in enumerate(cs)}))
    return F, th0, cs, la

def lsfit(F, X, z, th0, log_out=False, tol=1e-10):
    """Fit constants th and output (a, b): identity: variable projection on z; log_out: LM on exp(a + b F) - z. -> th, coef, mu."""
    def proj(th):
        D = np.c_[np.ones(len(X)), F(X, th).T]
        if not np.isfinite(D).all(): return None, None
        c = np.linalg.lstsq(D, np.log(z) if log_out else z, rcond=None)[0]; return D, c
    res = lambda th: (lambda D, c: np.full(len(X), 1e6) if D is None else (np.log(z) if log_out else z) - D @ c)(*proj(th))
    th = least_squares(res, th0, method="lm", xtol=tol, ftol=tol, max_nfev=200 * (len(th0) + 1)).x if len(th0) else th0
    D, c = proj(th)
    if D is None: return th, None, None
    if log_out:
        r = least_squares(lambda v: np.exp(np.clip(np.c_[np.ones(len(X)), F(X, v[:len(th)]).T] @ v[len(th):], -700, 700)) - z, np.r_[th, c], method="lm", xtol=tol, ftol=tol, max_nfev=2000)
        th, c = r.x[:len(th)], r.x[len(th):]; D = np.c_[np.ones(len(X)), F(X, th).T]; return th, c, np.exp(np.clip(D @ c, -700, 700))
    return th, c, D @ c

def fit(X, y, at, sweeps=40, chains=3, widths=(6, 3), kmax=4, fams=None, mv=G.MOVES, seed=0, init=None, top=6):
    t0 = time.time(); fams = fams or (("gaussian", "lognormal") if y.min() > 0 else ("gaussian",)); runs = {}
    for fam in fams:
        out, tr = G.run(X, y, sweeps, chains, widths=widths, kmax=kmax, atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam, mv=mv, seed=seed, init=init)
        runs[fam] = (out, tr, logsumexp([d["lm"] for d in out.values()]))
    fam = max(runs, key=lambda f: runs[f][2]); out, tr, _ = runs[fam]
    g = G.Graph(X, y, widths=widths, kmax=kmax, atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam)
    lm = np.array([d["lm"] for d in out.values()]); w = np.exp(lm - lm.max()); w /= w.sum(); mass = {}
    for d, wi in zip(out.values(), w): mass[d["key"]] = mass.get(d["key"], 0) + wi
    best = {}
    for d in sorted(out.values(), key=lambda d: -d["lm"]):
        if d["key"] not in best and len(best) < top: best[d["key"]] = d
    z = np.log(y) if fam == "lognormal" else y; cand = []
    for k, d in best.items():  # each structure: grid constants (exact rationals) vs freed constants at 1/2 log2 N bits each
        F, th0, cs, la = evaluator(g, d["state"], at); g.set(d["state"]); prior = d["lm"] - g.LL; cand.append((d["lm"], k, d, th0, False))
        if len(th0) and fam != "poisson":
            th, c, mu = lsfit(F, X, z, th0)
            if mu is not None and np.isfinite(mu).all():
                lev = g.lev(g.yy - np.sum((z - mu) ** 2), len(d["state"][2])); cand.append((lev + prior - len(th0) / 2 * np.log(len(y)), k, d, th, True))
    sc, k, d, th, freed = max(cand, key=lambda c: c[0])
    tops = [(lambda ks: max(set(ks), key=ks.count))([t[1] for t in tr_[len(tr_) // 2:]]) for tr_ in tr]  # modal structure per chain
    g.set(d["state"]); L = g.live(); rootnodes = {v - g.S0 for v, _ in g.R if v >= g.S0}
    nat = sum(g.nc + g.p <= v < g.S0 for v in [r[0] for r in g.R] + [g.sl[q, j, 0] for q in np.flatnonzero(L) for j in (0, 1)])
    return dict(fam=fam, key=k, mass=float(mass[k]), score=float(sc), freed=freed, state=d["state"], th=np.asarray(th), g=g, at=at,
                K=len(g.R), nodes=int(L.sum()), internal=int(L.sum() - len(rootnodes & set(np.flatnonzero(L)))), atoms_used=int(nat),
                glm_degenerate=bool(len(g.R) >= 2 and L.sum() == 0), chains_agree=float(np.mean([t == tops[0] for t in tops])), chain_tops=tops,
                X=X, y=y, logZ={f: float(r[2]) for f, r in runs.items()}, n_graphs=len(out), secs=time.time() - t0, trace=[t[0] for t in tr[0]])

def check(r, Xg, fg, tol, Xtr=None):
    r["Xg"] = Xg
    """Refit the MAP structure (all constants free) to the noiseless target; exact match + no root refitting to ~0."""
    F, th0, _, _ = evaluator(r["g"], r["state"], r["at"]); th0 = r["th"] if len(r["th"]) == len(th0) else th0
    th, c, mu = lsfit(F, Xg, fg, th0, log_out=r["fam"] != "gaussian", tol=1e-15)
    if mu is None: return False, None
    Fv = F(Xg, th); term = np.min(np.abs(c[1:]) * np.std(Fv, 1)) / np.std(fg if r["fam"] == "gaussian" else np.log(fg))
    big = np.max(np.abs(c[1:]) * np.std(Fv, 1)) / np.std(fg if r["fam"] == "gaussian" else np.log(fg))  # cancelling near-duplicate roots
    ok = bool(np.isfinite(mu).all() and np.abs(mu - fg).max() < tol * np.abs(fg).max() and term > 1e-6 and big < 1e3 and np.all(np.abs(th) > 1e-8))
    return ok, dict(th=th.tolist(), coef=c.tolist(), maxerr=float(np.abs(mu - fg).max() / np.abs(fg).max()))

def summary(r, extra):
    return dict(extra, fam=r["fam"], key=r["key"], mass=round(r["mass"], 4), freed=r["freed"], K=r["K"], nodes=r["nodes"], internal=r["internal"],
                atoms_used=r["atoms_used"], glm_degenerate=r["glm_degenerate"], chains_agree=r["chains_agree"], logZ=r["logZ"],
                n_graphs=r["n_graphs"], secs=round(r["secs"], 1), lib_secs=round(r["at"]["secs"], 1), trace=[round(v, 2) for v in r["trace"][::5]])

def shard(it):  # SHARD=k/n: this process takes every n-th job (parallelise with processes)
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/")); it = list(it)
    if os.environ.get("REEXPORT"):  # only items whose committed run recovered (runs are seeded, hence deterministic): re-export their models
        rows = [r for r in map(json.loads, open(f"results/unified_{os.environ['REEXPORT']}.jsonl")) if r["recovered"]]
        it = [x for x in it if any(all(e in r.values() for e in (x if isinstance(x, tuple) else (x,))) for r in rows)]
    return [x for i, x in enumerate(it) if i % n == k]

def emit(row): print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)

# ---------------------------------------------------------------- suites
def classic(names=None, seeds=(0, 1, 2), lvls=(.01, .05)):
    import bench_classic as BC
    for name, lvl, seed in shard(itertools.product(names or list(BC.T), lvls, seeds)):
        if 1:
            X, y, Xg, fg = BC.data(name, lvl, seed); t = time.time(); at = atoms(X, y); r = fit(X, y, at); r["secs"] = time.time() - t
            ok, info = check(r, Xg, fg, 1e-6); emit(summary(r, dict(suite="classic", target=name, noise=lvl, seed=seed, recovered=ok, refit=info)) | export(r, f"classic_{name}_{lvl}_{seed}", ok, info))

def wide(names=None, seeds=(0, 1, 2), noises=("rel", "abs")):
    import bench_wide as BW
    for name, nz, seed in shard(itertools.product(names or list(BW.T), noises, seeds)):
        if 1:
            X, y, Xg, fg = BW.data(name, nz, seed); t = time.time(); at = atoms(X, y); r = fit(X, y, at); r["secs"] = time.time() - t
            ok, info = check(r, Xg, fg, 1e-8); emit(summary(r, dict(suite="wide", target=name, noise=nz, seed=seed, recovered=ok, refit=info)) | export(r, f"wide_{name}_{nz}_{seed}", ok, info))

def autofe(truths=("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "poisson-size", "gravity", "control", "single-exp-sat"), ps=(5,), Ns=(1000,), snrs=(10,), seeds=(0, 1, 2)):
    import bench_autofe as BA
    for truth, p, N, snr, seed in shard(itertools.product(truths, ps, Ns, snrs, seeds)):
        X, y, Xt, ft, yt, fam, true = BA.sim(truth, p, N, snr, seed); assert X.shape == (N, p) and Xt.shape == (2000, p) and ft.shape == (2000,) and fam in ("gaussian", "poisson"), (X.shape, Xt.shape, fam)
        t = time.time(); at = atoms(X, y); r = fit(X, y, at, kmax=p + 2, widths=(6, 3), fams=("poisson",) if fam == "poisson" else None)
        r["secs"] = time.time() - t; ok, info = check(r, Xt, ft, 1e-6)
        emit(summary(r, dict(suite="autofe", target=truth, p=p, N=N, snr=snr, seed=seed, recovered=ok, refit=info, true=list(true["keys"]), true_fam=fam)) | export(r, f"autofe_{truth}_{p}_{seed}", ok, info))

def single(names=None, seeds=(0,)):
    import bench as B
    for name, seed in shard(itertools.product(names or [k for k in B.TARGETS if isinstance(k, str)], seeds)):
        f, D = B.TARGETS[name]
        if 1:
            rng = np.random.default_rng(seed); x = rng.uniform(B.LO, B.HI, B.N); fx = f(x); y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N)
            X, Xg = x[:, None], np.linspace(B.LO, B.HI, 1000)[:, None]; t = time.time(); at = atoms(X, y); r = fit(X, y, at); r["secs"] = time.time() - t
            ok, info = check(r, Xg, f(Xg[:, 0]), 1e-6); emit(summary(r, dict(suite="single", target=name, depth=D, seed=seed, recovered=ok, refit=info)) | export(r, f"single_{name}_{seed}", ok, info))

DEEP = {  # targets that need composition inside a term (name: f, box)
    "parallel x y/(x + y)": (lambda X: X[:, 0] * X[:, 1] / (X[:, 0] + X[:, 1]), [(.5, 3)] * 2),
    "sqrt(x^2 + y^2) z": (lambda X: np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2) * X[:, 2], [(.5, 3)] * 3),
    "exp(-x y)/(1 + z)": (lambda X: np.exp(-X[:, 0] * X[:, 1]) / (1 + X[:, 2]), [(.2, 1.5)] * 2 + [(.5, 3)]),
    "nested MM S/(1 + S + I/2)": (lambda X: X[:, 0] / (1 + X[:, 0] + X[:, 1] / 2), [(.1, 5), (0, 3)]),
}
def deep(names=None, seeds=(0,), lvl=.01, **kw):
    import bench_classic as BC
    T = dict(DEEP, **{k: (lambda k: (lambda X: BC.f_of(k, X), BC.T[k][2]))(k) for k in BC.T if k.split()[0] in ("Planck", "competitive", "Haldane", "Bateman")})
    for name, seed in shard(itertools.product(names or list(T), seeds)):
        f, box = T[name]
        if 1:
            rng = np.random.default_rng(seed); lo, hi = np.array(box, float).T; X = rng.uniform(lo, hi, (300, len(box))); fx = f(X)
            y = fx + lvl * np.sqrt(np.mean(fx ** 2)) * rng.standard_normal(300); Xg = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box)))
            t = time.time(); at = atoms(X, y); r = fit(X, y, at, **kw); r["secs"] = time.time() - t; ok, info = check(r, Xg, f(Xg), 1e-6)
            emit(summary(r, dict(suite="deep", target=name, noise=lvl, seed=seed, recovered=ok, refit=info, cfg=str(kw))) | export(r, f"deep_{name}_{seed}", ok, info))

ODES = {  # name: (state names, rhs strings, z0, test z0, T); same systems / derivative estimator as pde_ode.py (SG w=31 cubic, stride 10, 1% noise)
    "exp decay": (["x"], ["-0.7*x"], [2.], [8.], 5), "logistic": (["x"], ["1.3*x - 0.13*x**2"], [.5], [15.], 8),
    "damped oscillator": (["x", "v"], ["v", "-4*x - 0.3*v"], [2., 0.], [-1., 3.], 10),
    "Lotka-Volterra": (["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [.5, 1.5], 15), "pendulum": (["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8)}
def ode(names=None, noise=.01):
    from scipy.integrate import solve_ivp
    from scipy.signal import savgol_filter as sg
    for name in shard(names or list(ODES)):
        sn, rhs, z0, z1, T = ODES[name]; syms = sp.symbols(sn, real=True); F = sp.lambdify(syms, [sp.sympify(r, locals=dict(zip(sn, syms))) for r in rhs]); t = np.linspace(0, T, 1000)
        sim = lambda z: solve_ivp(lambda _, z: F(*z), t[[0, -1]], z, t_eval=t, rtol=1e-9, atol=1e-9).y.T
        Z = sim(z0); Zn = Z + noise * Z.std(0) * np.random.default_rng(0).standard_normal(Z.shape)
        Zs, dZ = sg(Zn, 31, 3, axis=0)[15:-15:10], sg(Zn, 31, 3, deriv=1, delta=t[1], axis=0)[15:-15:10]; Xg = np.r_[Z, sim(z1)][::5]; fgs = np.array([F(*z) for z in Xg], float)
        for i, v in enumerate(sn):
            t0 = time.time(); at = atoms(Zs, dZ[:, i]); r = fit(Zs, dZ[:, i], at); r["secs"] = time.time() - t0; ok, info = check(r, Xg, fgs[:, i], 1e-6)
            emit(summary(r, dict(suite="ode", target=f"{name}: d{v}/dt = {rhs[i]}", system=name, seed=0, noise=noise, recovered=ok, refit=info)) | export(r, f"ode_{name}_{v}", ok, info))

def sanity(seeds=range(10)):
    """Must-pass: (1) linear regression, p = 3/5/10, sparse and dense, x ~ N(0,1) (negative values); (2) power laws, lognormal noise."""
    import statsmodels.api as sm
    cases = [("lin", p, dense) for p in (3, 5, 10) for dense in (False, True)] + [("allometric", 1, None), ("powlaw2", 2, None)]
    for (kind, p, dense), seed in shard(itertools.product(cases, seeds)):
        rng = np.random.default_rng([seed, p, int(bool(dense)), len(kind)])
        if kind == "lin":
            X = rng.standard_normal((200, p)); beta = np.where(np.arange(p) < (p if dense else min(3, p)), rng.choice([-1, 1], p) * rng.uniform(.5, 2, p), 0)
            y = 1 + X @ beta + rng.standard_normal(200); true = {f"x{j + 1}" for j in np.flatnonzero(beta)}; ols = sm.OLS(y, np.c_[np.ones(200), X]).fit()
            ref = dict(ols_sig={f"x{j + 1}" for j in range(p) if abs(ols.tvalues[j + 1]) > 1.96}, ols=ols.params[1:].tolist(), ols_sd=ols.bse[1:].tolist())
        else:
            X = rng.uniform(.5, 50, (200, 1)) if p == 1 else rng.uniform(.5, 5, (200, 2)); a = [.75] if p == 1 else [1.5, -.5]
            y = 3.4 * np.prod(X ** a, 1) * np.exp(.05 * rng.standard_normal(200)); true = {f"ln(x{j + 1})" for j in range(p)}; beta = np.array(a)
            ols = sm.OLS(np.log(y), np.c_[np.ones(200), np.log(X)]).fit(); ref = dict(ols=ols.params[1:].tolist(), ols_sd=ols.bse[1:].tolist())
        at = atoms(X, y) if p <= 2 else atoms(X, y, pmax=0); r = fit(X, y, at, kmax=p + 2, sweeps=40, chains=2)
        keys = set(r["key"].split(" + ")); F, th0, _, _ = evaluator(r["g"], r["state"], at)
        D = np.c_[np.ones(len(y)), F(X, th0).T]; z = np.log(y) if r["fam"] == "lognormal" else y; c, *_ = np.linalg.lstsq(D, z, rcond=None)
        g_ = len(y); s2 = np.sum((z - D @ c) ** 2) / (len(y) - D.shape[1]); sd = np.sqrt(np.diag(s2 * g_ / (1 + g_) * np.linalg.inv(D.T @ D)))
        Xg = rng.standard_normal((2000, p)) if kind == "lin" else (rng.uniform(.5, 50, (2000, 1)) if p == 1 else rng.uniform(.5, 5, (2000, 2)))
        fg = 1 + Xg @ beta if kind == "lin" else 3.4 * np.prod(Xg ** beta, 1); fok = check(r, Xg, fg, 1e-6)[0] and len(keys) <= len(true)
        emit(dict(suite="sanity", kind=kind, p=p, dense=dense, seed=seed, fam=r["fam"], key=r["key"], exact=keys == true, function_exact=fok, passed=fok, spurious=sorted(keys - true),
                  missed=sorted(true - keys), mass=round(r["mass"], 4), coef=dict(zip([r["g"].expr(v, u) for v, u in r["g"].R], (g_ / (1 + g_) * c[1:]).tolist())),
                  sd=sd[1:].tolist(), true_beta=beta.tolist(), secs=round(r["secs"], 1), logZ=r["logZ"]) | ref)
        assert fok, (kind, p, dense, seed, r["key"])  # pass = refit equals the true function with no more terms than the truth (a sparser reparametrisation such as ln(x2/x1^3) counts)

# ---------------------------------------------------------------- exact export (sympy) + Lean JSON (extract_lean.py schema)
def snap(v, sd):  # exact constant: small rational, or rational multiple of pi / e, else float (flagged)
    for q in (1, 2, 3, 4, 5, 6, 8, 10, 12):
        for base, nm in ((1, ""), (np.pi, "*pi"), (np.e, "*E")):
            r = Fraction(round(v / base * q), q)
            if r and abs(float(r) * base - v) <= max(2 * sd, 1e-9 * abs(v)): return f"{r}{nm}", True
    return repr(float(v)), False

def laplace_snap(r):
    """Noisy-data refit of the chosen structure -> (th, coef, sd_th, sd_coef) with Laplace sd (Gauss-Newton J'J, s2 = SSE/(N-k)); None for poisson."""
    if r["fam"] == "poisson": return None
    F, th0, cs, la = evaluator(r["g"], r["state"], r["at"]); X = r["X"]; z = np.log(r["y"]) if r["fam"] == "lognormal" else r["y"]; th = np.asarray(r["th"], float)
    if r["freed"] and len(th): th, c, _ = lsfit(F, X, z, th)
    else: c = np.linalg.lstsq(np.c_[np.ones(len(X)), F(X, th).T], z, rcond=None)[0]
    mu = lambda v: np.c_[np.ones(len(X)), F(X, v[:len(th)]).T] @ v[len(th):]; v0 = np.r_[th, c]; m0 = mu(v0)
    J = np.stack([(mu(v0 + h) - m0) / 1e-6 for h in 1e-6 * np.eye(len(v0))], 1); s2 = np.sum((z - m0) ** 2) / (len(X) - len(v0))
    sd = np.sqrt(np.diag(s2 * np.linalg.pinv(J.T @ J))); return th, c, sd[:len(th)], sd[len(th):]

def rat(v, sd):  # simplest rational (smallest denominator bound) inside the 95% interval; (str, snapped?)
    for b in range(1, 2001):
        f = Fraction(v).limit_denominator(b)
        if abs(float(f) - v) <= 1.96 * sd: return str(f), True
    return repr(float(v)), False

def export(r, name, ok, info):
    """Exact sympy equation and the graph JSON (pure eml nodes with weighted slots) for extract_lean.py; written if recovered."""
    if not ok: return dict(equation=None, lean_json=None)
    g = r["g"]; g.set(r["state"]); F, th0, cs, la = evaluator(g, r["state"], r["at"]); th = np.asarray(info["th"]); coef = info["coef"]
    ls = laplace_snap(r)
    if ls is not None: th, coef = ls[0], list(ls[1])
    sdt = ls[2] if ls is not None else None; sdc = ls[3] if ls is not None else None
    sn_ = (lambda v, i, sd: rat(v, sd[i])) if ls is not None else (lambda v, i, sd: snap(v, 1e-6 * (1 + abs(v))))
    cval = {c: sp.nsimplify(sn_(th[i], i, sdt)[0], rational=True) for i, c in enumerate(cs)}; flt = []
    pos = g.base[g.nc:g.nc + g.p].min(1) > 0; xs = [sp.Symbol(f"x{j}", positive=True) if pos[j] else sp.Symbol(f"x{j}", real=True) for j in range(g.p)]
    def S(v, u=0):  # sympy value of source v under unary u
        if v < g.nc: e = sp.Rational(Fraction(G.CONSTS[v]).limit_denominator(100))
        elif v < g.nc + g.p: e = xs[v - g.nc]
        elif v < g.S0:
            i = v - g.nc - g.p; j = len(cs) + sum(M.ncol(r["at"]["spec"][k][0]) for k in la[:la.index(i)]); col = r["at"]["spec"][i][0]
            vals = iter([sp.nsimplify(sn_(t, j + n_, sdt)[0], rational=True) for n_, t in enumerate(th[j:j + M.ncol(col)])]); e = msym(col, xs, vals)
        else:
            q = v - g.S0; a, b = [cval.get((q, k)) if (q, k) in cval else S(*g.sl[q, k]) for k in (0, 1)]
            e = [lambda a, b: sp.exp(a) - sp.log(b), sp.Add, lambda a, b: a - b, sp.Mul, lambda a, b: a / b][g.op[q]](a, b)
        return [lambda e: e, sp.log, sp.exp, lambda e: e ** 2, sp.sqrt, lambda e: 1 / e, lambda e: -e, sp.sin, sp.cos][u](e)
    sn = [sn_(cv, i, sdc) if ls is not None else snap(cv, 1e-4 * (1 + abs(cv))) for i, cv in enumerate(coef)]; bs = [sp.nsimplify(s, rational=True) for s, _ in sn]; flt = [s for s, e in sn if not e]
    Rx = [S(v, u) for v, u in g.R]; eta = bs[0] + sum(b * e for b, e in zip(bs[1:], Rx)); eq = sp.exp(eta) if r["fam"] != "gaussian" else eta
    js = to_lean_json(g, "lognormal" if r["fam"] != "gaussian" else "gaussian", bs, Rx)
    if js is not None:  # side conditions (log arguments > 0) must hold on the simulator's sampling box: training inputs and the fresh grid
        import extract_lean as EL
        js["assume"] = [str(c) for c in EL.build(js)["conds"]]; Xb = np.r_[g.base[g.nc:g.nc + g.p].T, r["Xg"]]
        js["assume_holds_on_box"] = bool(all((sp.lambdify(sp.symbols(f"x0:{g.p}"), sp.sympify(c), "numpy")(*Xb.T) > 0).all() for c in js["assume"]))  # False: the snapped graph is undefined on part of the box
        os.makedirs("results/graph_models", exist_ok=True); fn = "".join(ch if ch.isalnum() else "_" for ch in name)[:80]
        js["name"] = fn; json.dump(js, open(f"results/graph_models/{fn}.json", "w"), indent=1)
    return dict(equation=str(eq), float_constants=flt, lean_json=None if js is None else f"results/graph_models/{js['name']}.json")

def msym(col, xs, vals):  # macro_eml column -> sympy
    def ev(e):
        if e[0] == "x": return xs[e[1]]
        if e[0] == "cx": return next(vals) * xs[e[1]]
        if e[0] == "ix": return sp.I * next(vals) * xs[e[1]]
        if e[0] == "i": return sp.I
        if e[0] in M.U: return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp,
                                    ln=sp.log, sin=sp.sin, cos=sp.cos)[e[0]](ev(e[1]))
        return dict(add=sp.Add, sub=lambda a, b: a - b, mul=sp.Mul, div=lambda a, b: a / b)[e[0]](ev(e[1]), ev(e[2]))
    G_ = ev(col[1]); return sp.re(G_) if col[0] == "id" and G_.has(sp.I) else G_ if col[0] == "id" else sp.log(G_) if col[0] == "ln" else sp.log(G_ + next(vals))

def to_lean_json(g, fam, bs, R):
    """Compile to extract_lean.py's schema: nodes are pure eml(left, right), each slot an affine form c + sum w * source.
    Rules (exact in C for nonzero arguments, principal Log): exp v = eml(v, 1); ln v = e - eml(1, v); a*b = exp(ln a + ln b);
    a/b and powers likewise; constants scale affinely; the linear part s of the output = e - eml(1, eml(s, 1)) (depth-2 GLM).
    Returns None for what this compiler does not express (sin, cos, complex values, other functions)."""
    eta = bs[0] + sum(b * e for b, e in zip(bs[1:], R))
    if eta.has(sp.I, sp.re, sp.im) or any(f.func not in (sp.exp, sp.log, sp.sin, sp.cos) for f in eta.atoms(sp.Function)): return None
    nodes = []
    def node(L, R_): nodes.append(dict(id=f"n{len(nodes)}", left=slot(L), right=slot(R_))); return {f"n{len(nodes) - 1}": sp.Integer(1)}
    def slot(a): return {"c": str(a.get("1", 0)), "w": {k: str(v) for k, v in a.items() if k != "1" and v != 0}}
    def lin(*ts):
        o = {}
        for c, a in ts:
            for k, v in a.items(): o[k] = sp.expand(o.get(k, 0) + c * v)  # (nsimplify rewrote rational multiples of E as products of prime powers)
        return o
    isc = lambda a: set(a) <= {"1"}
    EXP = lambda a: node(a, {"1": 1})
    LN = lambda a: lin((1, {"1": sp.E}), (-1, node({"1": 1}, a)))
    def sym(e):  # sympy expression -> affine form over x_j / nodes
        if e.is_number: return {"1": sp.nsimplify(e)}
        if e.is_Symbol: return {str(e): sp.Integer(1)}
        if e.is_Add: return lin(*[(1, sym(t)) for t in e.args])
        if e.is_Mul:
            cst = sp.Mul(*[t for t in e.args if t.is_number]); rest = [t for t in e.args if not t.is_number]
            if len(rest) == 1: return lin((cst, sym(rest[0])))
            return lin((cst, EXP(lin(*[(1, LN(sym(t))) for t in rest]))))
        if e.is_Pow: return EXP(lin((e.args[1], LN(sym(e.args[0])))))
        if e.func in (sp.sin, sp.cos):  # exact complex value: cos u = (e^{iu} + e^{-iu})/2, sin u = (e^{iu} - e^{-iu})/(2i); the argument must be affine
            u = sym(e.args[0]); iu, mu = EXP(lin((sp.I, u))), EXP(lin((-sp.I, u))); return lin((sp.Rational(1, 2), iu), (sp.Rational(1, 2), mu)) if e.func == sp.cos else lin((-sp.I / 2, iu), (sp.I / 2, mu))
        return EXP(sym(e.args[0])) if e.func == sp.exp else LN(sym(e.args[0]))
    def top(t):  # one additive term of the output; the output takes Re(b node), so cst * R * trig(u) = Re(cst' * exp(i u + ln R)) with ONE node
        tr = [f for f in sp.Mul.make_args(t) if f.func in (sp.sin, sp.cos)]
        if t.func is sp.Mul or t in tr:
            if len(tr) == 1 and all(not f.has(sp.sin, sp.cos) for f in sp.Mul.make_args(t) if f not in tr):
                f = tr[0]; cst = sp.Mul(*[q for q in sp.Mul.make_args(t) if q.is_number]); rest = [q for q in sp.Mul.make_args(t) if not q.is_number and q is not f]
                ex = [(1, sym(q.args[0])) if q.func == sp.exp else (q.args[1], LN(sym(q.args[0]))) if q.is_Pow else (1, LN(sym(q))) for q in rest]
                return lin((cst * (1 if f.func == sp.cos else -sp.I), EXP(lin((sp.I, sym(f.args[0])), *ex))))
        return sym(t)
    tot = lin(*[(1, top(t)) for t in sp.Add.make_args(sp.expand(eta, deep=False))]); xl = {k: v for k, v in tot.items() if k.startswith("x") and v != 0}
    if xl: tot = lin((1, {k: v for k, v in tot.items() if not k.startswith("x")}), (1, {"1": sp.E}), (-1, node({"1": 1}, EXP(xl))))
    roots = [{"b": str(v), "node": k} for k, v in tot.items() if k.startswith("n") and v != 0]
    pos = g.base[g.nc:g.nc + g.p].min(1) > 0
    return dict(p=g.p, link="log" if fam == "lognormal" else "identity", domain={f"x{j}": "pos" for j in range(g.p) if pos[j]},
                a=str(tot.get("1", 0)), nodes=nodes, roots=roots, equation=str(sp.exp(eta) if fam == "lognormal" else eta)) if roots else None

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
