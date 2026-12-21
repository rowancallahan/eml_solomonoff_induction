"""Benchmarks for the single graph model v2 (graph_eml.py). usage: python bench_unified.py SUITE [names...] > results/v2_SUITE.jsonl   (SHARD=k/n to split)
  check13 (steps 1-3: truth outscores the old MAP), mixcheck (visit frequency = posterior mass), kernelcheck (proposal ratios), report (tables + figure), sanity, linreg, classic, wide, autofe, single, ode.
Noise: every run uses the generating noise (`noise`); when y > 0 the model is also run with the other of normal / lognormal and the domain rule
(higher log marginal likelihood) is reported as `rule_*`. Recovery = the MAP structure, free constants refit to the noiseless target (snapped rationals
fixed), matches it to the suite's tolerance with no root refitting to ~0 (the specialized pipelines' criterion)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np, sympy as sp
from scipy.special import logsumexp
import graph_eml as G
x = ("x", 0); LNC = ("ln", ("sh", x))
def emit(row): print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
def shard(it): k, n = map(int, os.environ.get("SHARD", "0/1").split("/")); return [x for i, x in enumerate(it) if i % n == k]
def key(st): return ("exp: " if st.top else "") + " + ".join(G.show(e) for e in st.trees)
def pred(st, X, v=None): v = st.v if v is None else v; K = len(st.trees); eta = G.Model.design(None, st.trees, v[1 + K:], X) @ v[:1 + K]; return np.exp(eta) if st.top else eta

def fit1(X, y, noise, **kw):
    t = time.time(); m, tr = G.fast(X, y, noise, **kw); st = m.polish(max(m.cache.values(), key=lambda s: s.lp)); lp = np.array([s.lp for s in m.cache.values()]); lp = lp[np.isfinite(lp)]
    half = [t_[len(t_) // 2:] for t_ in tr]; modal = [max(set(h), key=h.count) for h in half]; fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))  # snapped and free forms: one structure
    return dict(m=m, st=st, noise=noise, logZ=float(logsumexp(lp)), mass=float(np.exp(st.lp - logsumexp(lp))), visit=float(np.mean([fam(s) == fam(st) for h in half for s in h])),
                chains_agree=float(np.mean([fam(s) == fam(st) for s in modal])), chain_best=[round(max(s.lp for s in t_), 2) for t_ in tr], n_scored=len(m.cache), acc=m.acc, secs=time.time() - t,
                expanded=m.expanded, deep_mass=m.deep_mass, sweeps=[m.sweeps_shallow, m.sweeps if m.expanded else 0])

def fit(X, y, noise, **kw):
    """Run with the generating noise; if y > 0 and that is normal / lognormal also run the other one: the domain rule keeps the higher marginal likelihood."""
    r = {noise: fit1(X, y, noise, **kw)}
    if y.min() > 0 and noise != "poisson": o = "lognormal" if noise == "normal" else "normal"; r[o] = fit1(X, y, o, **kw)
    return r[noise], r[max(r, key=lambda n: r[n]["logZ"])]

def check(r, Xg, fg, tol):
    """Refit the MAP structure to the noiseless target; exact match, no root ~ 0, no cancelling roots, no constant ~ 0. Also 90% Laplace intervals vs the refit values."""
    st, m = r["st"], r["m"]; K = len(st.trees); M2 = G.Model(Xg, fg); _, v, _ = M2.fit(st.top, st.trees, st.v[1 + K:], tol=1e-15)
    if v is None: return False, None
    mu = pred(st, Xg, v); F = M2.design(st.trees, v[1 + K:])[:, 1:]; sc = np.abs(v[1:1 + K]) * F.std(0) / np.std(np.log(fg) if st.top else fg)
    ok = bool(np.isfinite(mu).all() and np.abs(mu - fg).max() < tol * np.abs(fg).max() and (K == 0 or sc.min() > 1e-6 and sc.max() < 1e3) and np.all(np.abs(v[1 + K:]) > 1e-8))
    _, _, J = m.fit(st.top, st.trees, st.v[1 + K:]); rr = m.res(st.top, m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]); se = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * (rr @ rr) / max(m.N - len(st.v), 1))
    return ok, dict(v=v.tolist(), est=st.v.tolist(), se=se.tolist(), covered90=(np.abs(st.v - v) <= 1.645 * se).tolist(), maxerr=float(np.abs(mu - fg).max() / np.abs(fg).max()),
                    test_rmse=float(np.sqrt(np.mean((pred(st, Xg) - fg) ** 2) / np.mean(fg ** 2))))

def sym(e, xs, th):  # tree -> sympy
    if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
    if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(next(th), 6); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
    a = [sym(c, xs, th) for c in e[1:]]
    return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul,
                sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
def equation(st, p):
    xs = sp.symbols(f"x1:{p + 1}", positive=True); K = len(st.trees); it = iter(st.v[1 + K:]); eta = sp.Float(st.v[0], 6) + sum(sp.Float(b, 6) * sym(e, xs, it) for b, e in zip(st.v[1:], st.trees))
    return str(sp.exp(eta) if st.top else eta)

def row(suite, X, y, noise, Xg, fg, tol, extra, post=None, **kw):
    g, d = fit(X, y, noise, **kw); out = dict(extra, suite=suite, noise=noise)
    for pre, r in (("", g), ("rule_", d)):
        ok, info = check(r, Xg, fg, tol); st = r["st"]
        out |= {pre + k: v for k, v in dict(recovered=ok, key=key(st), lp=round(st.lp, 2), K=len(st.trees), bits=round(float(G.bits(st.trees, X.shape[1])), 1), mass=round(r["mass"], 4), visit=round(r["visit"], 3),
                                            chains_agree=r["chains_agree"], logZ=round(r["logZ"], 2), secs=round(r["secs"], 1), expanded=r["expanded"], deep_mass=r["deep_mass"], sweeps=r["sweeps"]).items()}
        if pre == "": out |= dict(equation=equation(st, X.shape[1]), refit=info, chain_best=r["chain_best"], n_scored=r["n_scored"], acc=r["acc"], pool=len(r["m"].pth))
    out["rule_noise"] = d["noise"]; emit(out | (post(g, out) if post else {})); return g, d, out

# ---------------------------------------------------------------- suites
def check13():
    """allometric, Michaelis-Menten, Arrhenius (bench_classic truths, 1% noise, seed 0): truth = pipeline's form; old = the old graph MCMC's MAP
    (notes/single_graph_posterior.md). The old Michaelis-Menten MAP has two copies of ln(x + c): best over all pairs of grid starts."""
    import bench_classic as BC
    C = {"allometric 3.4 M^0.75": ((1, [("ln", x)]), (0, [("sqrt", x), x])), "Michaelis-Menten 2 S/(0.5 + S)": ((1, [("ln", ("sh", ("inv", x)))]), (0, [LNC, LNC])),
         "Arrhenius 5 exp(-4/T)": ((1, [("inv", x)]), (0, [("ln", ("sh", ("cube", x)))]))}
    for name, (tr, old) in C.items():
        X, y, _, _ = BC.data(name, .01, 0); m = G.Model(X, y); a = m.state(tr[0], [(e, None) for e in tr[1]]); V = [th for _, th in G.variants(LNC, X)]
        lo = max(m.fit(0, (LNC, LNC), np.r_[t1, t2])[0] for t1 in V for t2 in V if t1 < t2) + m.lprior(0, (LNC, LNC)) if old[1][0] == LNC else m.state(old[0], [(e, None) for e in old[1]]).lp
        emit(dict(suite="check13", target=name, truth_lp=round(a.lp, 2), old_map_lp=round(lo, 2), truth_minus_old=round(a.lp - lo, 2), truth_fit=a.v.tolist()))
        assert a.lp > lo, name

def mixcheck(sweeps=1500, chains=8):
    """MH exactness: 8 cold chains (4 from the screen's best state, 4 from the empty graph), pooled visits after burn-in vs the posterior mass among all scored structures."""
    import bench_classic as BC
    rng = np.random.default_rng(0); Xl = rng.standard_normal((60, 3)); P = {"linear p=3, weak signal": (Xl, 1 + .35 * Xl[:, 0] + .25 * Xl[:, 1] + rng.standard_normal(60))}
    X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); P["Michaelis-Menten, N=40, 5% noise"] = (X, y)
    for name, (X, y) in P.items():
        m, tr = G.run(X, y, chains=chains, betas=(1.,), sweeps=sweeps, steps=5); h = [s for t in tr for s in t[sweeps // 5:]]; lp = np.array([s.lp for s in m.cache.values()]); Z = logsumexp(lp[np.isfinite(lp)])
        top = sorted(m.cache.values(), key=lambda s: -s.lp)[:6]; fr = [h.count(s) / len(h) for s in top]; ms = [float(np.exp(s.lp - Z)) for s in top]; per = [[t[sweeps // 5:].count(s) / (sweeps - sweeps // 5) for s in top[:2]] for t in tr]
        sh = float(np.max(np.abs(np.array(fr) / sum(fr) - np.array(ms) / sum(ms))))  # shares among the 6: mass is normalised over scored structures only, visits also go to others
        emit(dict(suite="mixcheck", problem=name, states=[key(s) for s in top], visit=np.round(fr, 3).tolist(), mass=np.round(ms, 3).tolist(), max_abs_diff=round(max(abs(a - b) for a, b in zip(fr, ms)), 3),
                  max_share_diff=round(sh, 3), per_chain_top2=np.round(per, 2).tolist(), n_scored=len(m.cache), acc=m.acc))
        assert sh < .05, (name, fr, ms)

def kernelcheck(n=20000):
    """Proposal ratios: from a state x propose n times with each move (nothing accepted); for the most proposed x' propose n times back.
    The log ratio the move reports must equal log(freq(x' -> x) / freq(x -> x')). (block reaches a state by several paths, each with its own ratio: range shown.)"""
    import bench_classic as BC, collections
    X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); m = G.Model(X, y); m.build(); ln = ("ln", x)
    class Rec(G.Chain):
        def mh(s, st2, lq): s.log.append((st2, lq))
    def props(st, mv, seed):
        ch = Rec(st, 1., seed); ch.log = []; [getattr(m, mv)(ch) for _ in range(n)]; c = collections.Counter(s for s, _ in ch.log); return {s: (c[s] / n, [l for s2, l in ch.log if s2 is s]) for s in c}
    for mv in G.MOVES:
        x0 = m.state(0, [(ln, None)] + [(x, None)] * (mv == "block")); P = props(x0, mv, 1)
        for x2 in sorted([s for s in P if s is not x0 and np.isfinite(s.lev)], key=lambda s: -P[s][0])[:4]:
            Q = props(x2, mv, 2); emp = float(np.log(Q[x0][0] / P[x2][0])); used = (min(P[x2][1]), max(P[x2][1])); se = float(np.sqrt(1 / (n * Q[x0][0]) + 1 / (n * P[x2][0])))
            emit(dict(suite="kernelcheck", move=mv, x=key(x0), x2=key(x2), q_fwd=round(P[x2][0], 4), q_rev=round(Q[x0][0], 4), log_ratio_empirical=round(emp, 3), log_ratio_used=np.round(used, 3).tolist(), se=round(se, 3)))
            assert used[0] - 4 * se - 1e-9 <= emp <= used[1] + 4 * se + 1e-9, (mv, key(x2), emp, used, se)

def classic(names=None, seeds=(0, 1, 2), lvls=(.01, .05)):
    import bench_classic as BC
    for name, lvl, seed in shard(itertools.product(names or list(BC.T), lvls, seeds)):
        X, y, Xg, fg = BC.data(name, lvl, seed); row("classic", X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed)

def hard(names=None, seeds=(0, 1, 2), lvls=(.01, .05)):
    """The 7 hard classic targets of notes/deep_search.md: fast path with the deep moves (deep_moves.MOVES) in the expanded phase."""
    import bench_classic as BC, deep_moves as DM
    for name, lvl, seed in shard(itertools.product(names or list(DM.TRUTH), lvls, seeds)):
        X, y, Xg, fg = BC.data(name, lvl, seed); row("hard", X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed, mv=DM.MOVES)

def wide(names=None, seeds=(0, 1, 2), noises=("rel", "abs")):
    import bench_wide as BW
    for name, nz, seed in shard(itertools.product(names or list(BW.T), noises, seeds)):
        X, y, Xg, fg = BW.data(name, nz, seed); row("wide", X, y, "lognormal" if nz == "rel" and y.min() > 0 else "normal", Xg, fg, 1e-8, dict(target=name, nz=nz, seed=seed, p=X.shape[1]), seed=seed)

def autofe(truths=("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "gravity", "single-exp"), seeds=(0, 1, 2)):
    import bench_autofe as BA
    for truth, seed in shard(itertools.product(truths, seeds)):
        X, y, Xt, ft, yt, fam, true = BA.sim(truth, 5, 1000, 10, seed); row("autofe", X, y, "lognormal" if fam == "lognormal" else "normal", Xt, ft, 1e-6, dict(target=truth, seed=seed, p=5, true=list(true["keys"])), seed=seed)

def single(names=None, seeds=(0,)):
    import bench as B
    for name, seed in shard(itertools.product(names or [k for k in B.TARGETS if isinstance(k, str)], seeds)):
        f, D = B.TARGETS[name]; rng = np.random.default_rng(seed); xv = rng.uniform(B.LO, B.HI, B.N); fx = f(xv); y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N)
        Xg = np.linspace(B.LO, B.HI, 1000)[:, None]; row("single", xv[:, None], y, "normal", Xg, f(Xg[:, 0]), 1e-6, dict(target=name, depth=D, seed=seed, p=1), seed=seed)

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
        for i, v in enumerate(sn): row("ode", Zs, dZ[:, i], "normal", Xg, fgs[:, i], 1e-6, dict(target=f"{name}: d{v}/dt = {rhs[i]}", system=name, seed=0, p=len(sn)))

def odd(names=None, seeds=(0, 1)):
    """bench_odd.py (from bl-tabpfn): p = 10, N = 1000, 5% noise, train on the lower 70% of every range; recovery on the noiseless train box, R2 on the upper 30%."""
    import bench_odd as BO
    for name, seed in shard(itertools.product(names or list(BO.TRUTHS), seeds)):
        D = BO.sim(name, seed); ext = lambda g, out: dict(ext_r2=float(1 - np.mean((pred(g["st"], D["Xe"]) - D["fe"]) ** 2) / np.var(D["fe"])))
        row("odd", D["X"], D["y"], "normal", D["Xg"], D["fg"], 1e-6, dict(target=name, seed=seed, p=10), ext, seed=seed)

def sanity(seeds=range(10)):
    """Must-pass: (1) linear regression, p = 3/5/10, sparse and dense, x ~ N(0,1) (negative values); (2) power laws, lognormal noise. Same data as the old graph model's suite."""
    import statsmodels.api as sm
    cases = [("lin", p, dense) for p in (3, 5, 10) for dense in (False, True)] + [("allometric", 1, None), ("powlaw2", 2, None)]; fails = []
    for (kind, p, dense), seed in shard(itertools.product(cases, seeds)):
        rng = np.random.default_rng([seed, p, int(bool(dense)), len(kind)])
        if kind == "lin":
            X = rng.standard_normal((200, p)); beta = np.where(np.arange(p) < (p if dense else min(3, p)), rng.choice([-1, 1], p) * rng.uniform(.5, 2, p), 0)
            y = 1 + X @ beta + rng.standard_normal(200); true = {f"x{j + 1}" for j in np.flatnonzero(beta)}; ols = sm.OLS(y, np.c_[np.ones(200), X[:, beta != 0]]).fit()
        else:
            X = rng.uniform(.5, 50, (200, 1)) if p == 1 else rng.uniform(.5, 5, (200, 2)); a = [.75] if p == 1 else [1.5, -.5]
            y = 3.4 * np.prod(X ** a, 1) * np.exp(.05 * rng.standard_normal(200)); true = {f"ln(x{j + 1})" for j in range(p)}; beta = np.array(a); ols = sm.OLS(np.log(y), np.c_[np.ones(200), np.log(X)]).fit()
        Xg = rng.standard_normal((2000, p)) if kind == "lin" else (rng.uniform(.5, 50, (2000, 1)) if p == 1 else rng.uniform(.5, 5, (2000, 2))); fg = 1 + Xg @ beta if kind == "lin" else 3.4 * np.prod(Xg ** beta, 1)
        def post(g, out):  # pass = refit equals the true function with no more terms than the truth; exact = the very same roots; coefficients vs the oracle OLS on the true support
            ks = {G.show(e) for e in g["st"].trees}; ex = ks == true and g["st"].top == (kind != "lin"); N = 200
            dz = float(np.max(np.abs(g["st"].v - ols.params) / ols.bse)) if ex else None
            return dict(passed=out["recovered"] and out["K"] <= len(true), exact=ex, spurious=sorted(ks - true), missed=sorted(true - ks), coef_vs_ols_sd=dz, se_vs_ols=float(np.max(np.array(out["refit"]["se"]) / ols.bse)) if ex else None)
        g, d, out = row("sanity", X, y, "normal" if kind == "lin" else "lognormal", Xg, fg, 1e-6, dict(kind=kind, p=p, dense=dense, seed=seed), post, seed=seed)
        fails += [] if out["recovered"] and out["K"] <= len(true) else [(kind, p, dense, seed, out["key"])]
    assert not fails, fails  # must-pass suite

def linreg(names=None, seeds=range(5)):
    """bench_linreg REGIMES. Recovered = exactly the true inputs as leaf roots (+ exactly the true product root when there is an interaction), nothing else."""
    import bench_linreg as BL, linreg_mcmc as LM
    for name, seed in shard(itertools.product(names or list(BL.REGIMES), seeds)):
        cfg = BL.REGIMES[name]; X, y, Xt, yt, beta, gamma = BL.sim(seed=seed, **cfg); p = cfg["p"]; r = fit1(X, y, "normal", chains=2, seed=seed); st = r["st"]; bh, gh, other = np.zeros(p), None, []
        for e, b in zip(st.trees, st.v[1:]):
            if e[0] == "x": bh[e[1]] = b
            elif e[0] == "mul" and e[1][0] == e[2][0] == "x" and gh is None: gh = (e[1][1], e[2][1], float(b))
            else: other.append(G.show(e))
        sc = BL.score(beta, bh, gamma, gh); ok = sc["tp"] == sc["k"] and sc["fp"] == 0 and not other and (gh is None if gamma is None else bool(sc["interaction"]))
        emit(dict(suite="linreg", regime=name, seed=seed, p=p, N=len(y), recovered=bool(ok), other_roots=other, K=len(st.trees), key=key(st)[:300], lp=round(st.lp, 2), mass=round(r["mass"], 4), chains_agree=r["chains_agree"],
                  chain_best=r["chain_best"], test_r2=float(1 - np.mean((pred(st, Xt) - yt) ** 2) / np.var(yt)), secs=round(r["secs"], 1), n_scored=r["n_scored"], expanded=r["expanded"], deep_mass=r["deep_mass"], sweeps=r["sweeps"], **sc, base=LM.baselines(X, y, Xt, yt, beta, seed)))

def fullcheck(names=None, seeds=(0,)):
    """What the truncation misses: on each linreg regime, the fast path vs a full v2 run (all moves, 40 sweeps, no early stop) on the same data.
    added_mass = posterior mass of the states only the full run scored, among all states either run scored (added_deep_mass: those with a non-shallow root)."""
    import bench_linreg as BL
    for name, seed in shard(itertools.product(names or list(BL.REGIMES), seeds)):
        X, y, *_ = BL.sim(seed=seed, **BL.REGIMES[name]); t = time.time(); mf, _ = G.fast(X, y, chains=2, seed=seed); tf = time.time() - t; m2, _ = G.run(X, y, chains=2, seed=seed)
        lz = lambda C: logsumexp([s.lp for s in C if np.isfinite(s.lp)]); bf, b2 = (max(m.cache.values(), key=lambda s: s.lp) for m in (mf, m2)); new = [s for k, s in m2.cache.items() if k not in mf.cache]
        emit(dict(suite="fullcheck", regime=name, seed=seed, fast_key=key(bf)[:200], full_key=key(b2)[:200], same_map=key(bf) == key(b2), full_minus_fast_lp=round(b2.lp - bf.lp, 2),
                  added_mass=float(np.exp(lz(new) - np.logaddexp(lz(mf.cache.values()), lz(new)))) if new else 0., added_deep_mass=float(np.exp(lz(dn) - np.logaddexp(lz(mf.cache.values()), lz(new)))) if (dn := [s for s in new if not all(map(G.shallow, s.trees))]) else 0., deep_mass_estimate=mf.deep_mass, fast_secs=round(tf, 1), full_secs=round(time.time() - t - tf, 1)))

def report():
    """Tables for notes/graph_v2.md (stdout) and figures/v2_recovery.png from results/v2_*.jsonl, the old graph model (results/unified_*.jsonl) and the specialized pipelines."""
    import collections, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; med = lambda v: float(np.median(v)) if len(v) else float("nan"); S = ("sanity", "linreg", "classic", "wide", "autofe", "single", "ode")
    V = {s: L(f"v2_{s}") for s in S}; O = {s: L(f"unified_{s}") for s in S if s != "linreg"}; rec = lambda r: r.get("passed", r.get("recovered"))
    d4 = L("svi_bench_D4"); ode_spec = [e["eml_err"][2] for r in L("pde_ode") if r["system"] in ("exp decay", "logistic", "damped oscillator", "Lotka-Volterra", "pendulum + Fourier unit") for e in r["eqs"]]
    lin = [r["base"]["specialized"] for r in V["linreg"]]
    spec = dict(classic=("macro grammar", L("classic_macro")), wide=("enumeration", L("wide_enum")), single=("EML tree SVI, depth 4 (13 targets x 3 seeds)", d4),
                ode=("wide EML + Fourier unit", [dict(recovered=o, secs=float("nan")) for o in ode_spec]), linreg=("support sampler (no interactions)", [dict(recovered=b["exact"] and "int" not in r["regime"], secs=b["secs"]) for b, r in zip(lin, V["linreg"])]))
    frac = lambda R: f"{sum(map(bool, map(rec, R)))}/{len(R)}"; rows = []
    print("| suite | v2, generating noise | v2, domain rule | old graph model | specialized pipeline | v2 s/run (median) | old s | specialized s | chains agree | MAP mass | 90% interval coverage |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in S:
        R = V[s]; o = O.get(s); sp = spec.get(s); cov = [c for r in R if r.get("refit") and r["recovered"] and s != "single" for c in r["refit"]["covered90"]]  # single: data are an affine map of the target, so refit values are not the truth
        print(f"| {s} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} |" if "rule_recovered" in R[0] else f"| {s} | {frac(R)} | = |", f"{frac(o) if o else '-'} | {sp[0] + ': ' + frac(sp[1]) if sp else '-'} | {med([r['secs'] for r in R]):.1f} |",
              f"{med([r['secs'] for r in o]):.1f} | " if o else "- |", f"{med([r['secs'] for r in sp[1]]):.1f} |" if sp else "- |", f"{np.mean([r['chains_agree'] for r in R]):.2f} | {med([r['mass'] for r in R]):.2f} | {np.mean(cov):.3f} ({len(cov)}) |" if cov else f"{np.mean([r['chains_agree'] for r in R]):.2f} | {med([r['mass'] for r in R]):.2f} | - |")
        rows.append((s, np.mean([bool(rec(r)) for r in R]), np.mean([bool(rec(r)) for r in o]) if o else np.nan, np.mean([bool(r["recovered"]) for r in sp[1]]) if sp else np.nan))
    by = lambda R, k="target": {t: [r for r in R if r[k] == t] for t in dict.fromkeys(r[k] for r in R)}
    print("\n| classic target | p | v2 | v2 rule | old graph | macro | v2 s | macro s | v2 MAP (seed 0, 1% noise) |\n|---|---|---|---|---|---|---|---|---|")
    bo, bm = by(O["classic"]), by(spec["classic"][1])
    for t, R in by(V["classic"]).items():
        print(f"| {t} | {R[0]['p']} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} | {frac(bo[t])} | {frac(bm[t])} | {med([r['secs'] for r in R]):.0f} | {med([r['secs'] for r in bm[t]]):.0f} | `{[r['key'] for r in R if r['seed'] == 0 and r['lvl'] == .01][0][:70]}` |")
    print("\n| wide target | v2 | v2 rule | old graph | enumeration |\n|---|---|---|---|---|"); bo, bm = by(O["wide"]), by(spec["wide"][1])
    for t, R in by(V["wide"]).items(): print(f"| {t} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} | {frac(bo[t])} | {frac(bm[t])} |")
    for s in ("autofe", "single", "ode"):
        print(f"\n| {s} target | v2 | old graph | v2 MAP (first run) |\n|---|---|---|---|"); bo = by(O[s])
        for t, R in by(V[s]).items(): print(f"| {t} | {frac(R)} | {frac(bo[t]) if t in bo else '-'} | `{R[0]['key'][:80]}` |")
    print("\n| linreg regime | p | N | v2 exact | tp / k | fp | interaction found | v2 test R2 | oracle R2 | v2 s | specialized exact support | its fp | its s | lasso exact | lasso fp | lasso s |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t, R in by(V["linreg"], "regime").items():
        m = lambda f: np.mean([f(r) for r in R]); b = lambda k, f: np.mean([r["base"][k][f] for r in R])
        print(f"| {t} | {R[0]['p']} | {R[0]['N']} | {frac(R)} | {m(lambda r: r['tp']):.1f} / {R[0]['k']} | {m(lambda r: r['fp'] + len(r['other_roots'])):.1f} | {sum(bool(r['interaction']) for r in R) if 'int' in t else '-'} | {m(lambda r: r['test_r2']):.3f} | {b('oracle', 'test_r2'):.3f} | {med([r['secs'] for r in R]):.0f} |",
              f"{sum(r['base']['specialized']['exact'] for r in R)}/{len(R)} | {b('specialized', 'fp'):.1f} | {b('specialized', 'secs'):.1f} | {sum(r['base']['lasso']['exact'] for r in R)}/{len(R)} | {b('lasso', 'fp'):.1f} | {b('lasso', 'secs'):.1f} |")
    print("\n| sanity case | passed | exact roots | spurious terms | domain rule noise | max abs(coef - OLS) / OLS sd | max se / OLS se | s |\n|---|---|---|---|---|---|---|---|")
    for t, R in by([dict(r, case=f"{r['kind']} p={r['p']}" + (" dense" if r["dense"] else " sparse" if r["kind"] == "lin" else "")) for r in V["sanity"]], "case").items():
        print(f"| {t} | {frac(R)} | {sum(r['exact'] for r in R)}/{len(R)} | {sum(len(r['spurious']) for r in R)} | {collections.Counter(r['rule_noise'] for r in R).most_common(1)[0][0]} | {max(r['coef_vs_ols_sd'] for r in R if r['exact']):.2g} | {max(r['se_vs_ols'] for r in R if r['exact']):.3f} | {med([r['secs'] for r in R]):.1f} |")
    for r in L("v2_check13"): print(f"\ncheck13 {r['target']}: truth {r['truth_lp']}, old MAP {r['old_map_lp']}, difference {r['truth_minus_old']} nats")
    for r in L("v2_mixcheck"): print(f"\nmixcheck {r['problem']}: visit {r['visit']} vs mass {r['mass']} (max abs diff {r['max_abs_diff']}, of shares among these 6: {r['max_share_diff']}); per-chain visit of the top 2: {r['per_chain_top2']}")
    K = L("v2_kernelcheck"); print(f"\nkernelcheck: {len(K)} state pairs over {len({r['move'] for r in K})} moves, max |empirical - used| outside the multi-path range = {max(max(r['log_ratio_used'][0] - r['log_ratio_empirical'], r['log_ratio_empirical'] - r['log_ratio_used'][1], 0) for r in K):.3f} (max se {max(r['se'] for r in K):.3f})")
    acc = collections.Counter(); [acc.update(r["acc"]) for r in V["classic"]]; print("\naccepted moves, classic (cold chains):", dict(acc))
    # figure: recovery fraction per suite; fixed categorical order (blue = v2, orange = old graph, aqua = specialized), direct value labels, light surface
    fig, ax = plt.subplots(figsize=(8, 4.6)); col = ("#257de0", "#f47230", "#00b894"); lab = ("graph v2 (one posterior)", "old graph model", "specialized pipeline"); n = len(rows)
    for j in range(3):
        for i, r in enumerate(rows):
            if np.isfinite(r[1 + j]): ax.barh(i + (j - 1) * .27, r[1 + j], .24, color=col[j], label=lab[j] if i == 2 else None); ax.text(r[1 + j] + .012, i + (j - 1) * .27, f"{100 * r[1 + j]:.0f}%", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(n), [f"{r[0]} ({len(V[r[0]])} runs)" for r in rows], color="#191919"); ax.invert_yaxis(); ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"], color="#666666")
    ax.set_xlabel("runs with the exact equation recovered", color="#666666"); ax.grid(axis="x", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3); ax.set_title("Exact recovery per suite", fontsize=10, color="#191919", loc="left", pad=24)
    fig.tight_layout(); fig.savefig("figures/v2_recovery.png", dpi=200)

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
