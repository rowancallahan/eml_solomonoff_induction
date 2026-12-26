"""Benchmarks for the single graph model v2 (graph_eml.py). usage: python bench_unified.py SUITE [names...] > results/fast_SUITE.jsonl   (SHARD=k/n to split)
  python bench_unified.py data FILE.csv [noise]: fit your own data (y in the last column) and print the equation, credible intervals and shares (post.py).
  SUITE in plot (minimal figure), sanity, linreg, classic. wide / autofe / single / ode and the sympy export: bench_suites.py.
Noise: every run uses the generating noise (`noise`); when y > 0 the model is also run with the other of normal / lognormal and the domain rule
(higher log marginal likelihood) is reported as `rule_*`. Recovery = the MAP structure, free constants refit to the noiseless target (snapped rationals
fixed), matches it to the suite's tolerance with no root refitting to ~0 (the specialized pipelines' criterion)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np
from scipy.special import logsumexp
import graph_eml as G, near
def emit(row): print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
def shard(it): k, n = map(int, os.environ.get("SHARD", "0/1").split("/")); return [x for i, x in enumerate(it) if i % n == k]
def key(st): return ("exp: " if st.top else "") + " + ".join(G.show(e) for e in st.trees)
def pred(st, X, v=None): v = st.v if v is None else v; K = len(st.trees); eta = G.Model.design(None, st.trees, v[1 + K:], X) @ v[:1 + K]; return np.exp(eta) if st.top else eta

def fit1(X, y, noise, **kw):
    t = time.time(); m, tr = G.fast(X, y, noise, **kw); ok = m.finite(); b = max(ok, key=lambda s: s.lp); st = m.polish(b); st0 = st if m.finite([st]) else b; st = m.icept(st0); assert m.finite([st]) and abs(st.lpr - m.lprior(st.top, st.trees)) < 1e-9; lp = np.array([s.lp for s in ok])
    half = [t_[len(t_) // 2:] for t_ in tr]; modal = [max(set(h), key=h.count) for h in half]; fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))  # snapped and free forms: one structure
    return dict(m=m, st=st, st0=st0, noise=noise,  # st: the reported equation, after the intercept test; st0: before it
                 logZ=float(logsumexp(lp)), mass=float(np.exp(logsumexp([s.lp for s in ok if fam(s) == fam(st)]) - logsumexp(lp))), visit=float(np.mean([fam(s) == fam(st) for h in half for s in h])),
                chains_agree=float(np.mean([fam(s) == fam(st) for s in modal])), chain_best=[round(max(s.lp for s in t_), 2) for t_ in tr], n_scored=len(m.cache), acc=m.acc, secs=time.time() - t,
                expanded=m.expanded, deep_mass=m.deep_mass, sweeps=[m.sweeps_shallow, m.sweeps if m.expanded else 0])

RIGHT = ((50, .93), (30, .93), (20, .92), (10, .90), (5, .84), (0, .79))  # share of leads above so many nats where many small effects were the truth: 200 sets with a short law and 100 without, weighed 1 : 1, w = 1/2: estimated on these sets, held on 300 fresh sets, on ln y only just; y -> exp(y), the lower of the two scales (notes/together.md)
def say(r, known=True):
    """The equation, always; then which of the two hypotheses won, and by what odds; how often that was right is estimated for equal prior odds and the default share of plain inputs only."""
    st = r["st"]; it = iter(st.v[1 + len(st.trees):]); eq = "".join([f"{st.v[0]:.4g}"] * bool(st.v[0] != 0 or not st.trees) + [f" {'+-'[int(b < 0)]} {abs(b):.4g}*{G.show(e, it)}" for b, e in zip(st.v[1:], st.trees)]); eq = eq[3:] if eq[:3] == " + " else "-" + eq[3:] if eq[:3] == " - " else eq; eq = f"equation ({r['noise']} noise): " + (f"exp({eq})" if st.top else eq)
    if "dense" not in r: return eq  # Poisson, linear_only
    s, n = r["dense"]; odds = "more than 1,000" if abs(n) > np.log(1000) else f"about {float(f'{np.exp(abs(n)):.2g}'):g}"
    more = f" On simulated data about {next(q for t, q in RIGHT if n > t):.0%} of such leads came from many small effects. Go by this share, not by the odds: they are too sure. A short law may still be true: {46 if s.top else 38} of 200 simulated sets with one gave this answer too." if n > 0 and known else " A short law may still be true."
    return "\n".join([eq] + r.get("near", [])) + "\n" + (f"Many small effects of all {len(s.trees)} inputs{' on ln y' if s.top else ''} are favoured by the evidence over the best equation, odds {odds} : 1.{more}" if n > 0 else f"The equation explains y better than many small effects of all inputs, odds {odds} : 1.")
def fit(X, y, noise, dense=1., **kw):
    """Run with the generating noise; if y > 0 and that is normal / lognormal also run the other one: the domain rule keeps the higher marginal likelihood.
    dense: prior odds of "many small effects" against the equations; 0: not computed. It never changes the search or the equation. The second result gets dense = (its State, log posterior odds against all scored graphs) and say = the two lines of the output. "near" = the lines on terms that are not settled (near.py), only for normal noise without the exp output, where they were tested; they end by the clock as the other last steps do: with the time that is left, at least 2% of the budget. Not for Poisson, nor for linear_only, where all inputs together are already one of the equations compared: there say is the equation alone."""
    two = y.min() > 0 and noise != "poisson"; B = kw.pop("budget", G.INF); r = {noise: fit1(X, y, noise, budget=B / (1 + two), **kw)}  # budget (seconds): half per noise model, the second gets what is left
    if two: o = "lognormal" if noise == "normal" else "normal"; r[o] = fit1(X, y, o, budget=B - r[noise]["secs"], **kw)
    w = max(r, key=lambda n: r[n]["logZ"])
    if noise == "poisson" or kw.get("linear_only"): r[w]["say"] = say(r[w])
    elif dense:
        s = max((G.dense(q["m"]) for q in r.values()), key=lambda s: s.lev); r[w] = r[w] | dict(dense=(s, float(s.lev - r[w]["logZ"] + np.log(dense))))
        if w == "normal" and not r[w]["st"].top: t, left = time.time(), []; r[w]["near"] = near.text(near.note(r[w]["m"], r[w]["st"], r[w]["m"].late(), left, r[w]["st0"])) + [f"Not checked for lack of time, whether settled: {'any term' if len(left) == len(r[w]['st'].trees) else ', '.join(left)}."] * bool(left); r[w]["near_secs"] = time.time() - t
        r[w]["say"] = say(r[w], dense == 1 and r[w]["m"].w == G.SHARE)
    return r[noise], r[w]
def data(a): """python bench_unified.py data FILE.csv [noise]: one header line, y in the last column -> the equation, the line on many small effects, and the intervals and shares of post.py"""; D = np.loadtxt(a[0], delimiter=",", skiprows=1); r = fit(D[:, :-1], D[:, -1], *(a[1:] or ["normal"]))[1]; print(r["say"]); import post; print(post.text(r["m"], r["st"], r["m"].finite()))

def check(r, Xg, fg, tol):
    """Refit the MAP structure to the noiseless target (with an intercept: one that was dropped must come out ~ 0); exact match, no root ~ 0, no cancelling roots, no constant ~ 0. Also 90% Laplace intervals vs the refit values."""
    st, m = r["st"], r["m"]; K = len(st.trees); M2 = G.Model(Xg, fg); _, v, _ = M2.fit(st.top, st.trees, st.v[1 + K:], tol=1e-15)
    if v is None: return False, None
    mu = pred(st, Xg, v); F = M2.design(st.trees, v[1 + K:])[:, 1:]; sc = np.abs(v[1:1 + K]) * F.std(0) / np.std(np.log(fg) if st.top else fg)
    ok = bool((st.v[0] != 0 or st.top or abs(v[0]) < tol * np.abs(fg).max()) and np.isfinite(mu).all() and np.abs(mu - fg).max() < tol * np.abs(fg).max() and (K == 0 or sc.min() > 1e-6 and sc.max() < 1e3) and np.all(np.abs(v[1 + K:]) > 1e-8))
    _, _, J = m.fit(st.top, st.trees, st.v[1 + K:]); rr = m.res(st.top, m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]); se = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * (rr @ rr) / max(m.N - len(st.v), 1))
    return ok, dict(v=v.tolist(), est=st.v.tolist(), se=se.tolist(), covered90=(np.abs(st.v - v) <= 1.645 * se).tolist(), maxerr=float(np.abs(mu - fg).max() / np.abs(fg).max()),
                    test_rmse=float(np.sqrt(np.mean((pred(st, Xg) - fg) ** 2) / np.mean(fg ** 2))))

def row(suite, X, y, noise, Xg, fg, tol, extra, post=None, **kw):
    g, d = fit(X, y, noise, **kw); out = dict(extra, suite=suite, noise=noise)
    for pre, r in (("", g), ("rule_", d)):
        ok, info = check(r, Xg, fg, tol); st = r["st"]
        out |= {pre + k: v for k, v in dict(recovered=ok, key=key(st), lp=round(st.lp, 2), K=len(st.trees), bits=round(float(G.bits(st.trees, X.shape[1], r["m"].w)), 1), mass=round(r["mass"], 4), visit=round(r["visit"], 3),
                                            chains_agree=r["chains_agree"], logZ=round(r["logZ"], 2), secs=round(r["secs"], 1), expanded=r["expanded"], deep_mass=r["deep_mass"], sweeps=r["sweeps"]).items()}
        if pre == "": out |= dict(refit=info, chain_best=r["chain_best"], n_scored=r["n_scored"], acc=r["acc"], pool=len(r["m"].pth))
    out["rule_noise"] = d["noise"]; emit(out | (post(g, out) if post else {})); return g, d, out

# ---------------------------------------------------------------- suites
def classic(names=None, seeds=(0, 1, 2), lvls=(.01, .05)):
    import bench_classic as BC
    for name, lvl, seed in shard(itertools.product(names or list(BC.T), lvls, seeds)):
        X, y, Xg, fg = BC.data(name, lvl, seed); row("classic", X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed)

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
    import bench_linreg as BL
    from sklearn.linear_model import LassoCV
    for name, seed in shard(itertools.product(names or list(BL.REGIMES), seeds)):
        cfg = BL.REGIMES[name]; X, y, Xt, yt, beta, gamma = BL.sim(seed=seed, **cfg); p = cfg["p"]; r = fit1(X, y, "normal", chains=2, seed=seed); st = r["st"]; bh, gh, other = np.zeros(p), None, []
        for e, b in zip(st.trees, st.v[1:]):
            if e[0] == "x": bh[e[1]] = b
            elif e[0] == "mul" and e[1][0] == e[2][0] == "x" and gh is None: gh = (e[1][1], e[2][1], float(b))
            else: other.append(G.show(e))
        r2 = lambda mu: float(1 - np.mean((mu - yt) ** 2) / np.var(yt)); T = np.flatnonzero(beta); D = lambda Z: np.c_[np.ones(len(Z)), Z[:, T]]; t = time.time(); ls = LassoCV(cv=5, n_jobs=1).fit(X, y); S = set(np.flatnonzero(ls.coef_))
        base = dict(lasso=dict(exact=S == set(T), fp=len(S - set(T)), test_r2=r2(ls.predict(Xt)), secs=round(time.time() - t, 1)), oracle=dict(test_r2=r2(D(Xt) @ np.linalg.lstsq(D(X), y, rcond=None)[0])))
        sc = BL.score(beta, bh, gamma, gh); ok = sc["tp"] == sc["k"] and sc["fp"] == 0 and not other and (gh is None if gamma is None else bool(sc["interaction"]))
        emit(dict(suite="linreg", regime=name, seed=seed, p=p, N=len(y), recovered=bool(ok), other_roots=other, K=len(st.trees), key=key(st)[:300], lp=round(st.lp, 2), mass=round(r["mass"], 4), chains_agree=r["chains_agree"],
                  chain_best=r["chain_best"], test_r2=float(1 - np.mean((pred(st, Xt) - yt) ** 2) / np.var(yt)), secs=round(r["secs"], 1), n_scored=r["n_scored"], expanded=r["expanded"], deep_mass=r["deep_mass"], sweeps=r["sweeps"], **sc, base=base))

def plot(pre="fast"):
    """Minimal check plot: recovered fraction per suite from results/{pre}_SUITE.jsonl (figures/{pre}_recovery.png); formatted tables: report_v2.py, fast_report.py."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = {s: [json.loads(l) for l in open(f"results/{pre}_{s}.jsonl")] for s in ("sanity", "linreg", "classic", "wide", "autofe", "single", "ode", "odd") if os.path.exists(f"results/{pre}_{s}.jsonl")}
    F = {s: np.mean([bool(r.get("passed", r["recovered"])) for r in v]) for s, v in R.items()}; print({s: f"{sum(bool(r.get('passed', r['recovered'])) for r in v)}/{len(v)}" for s, v in R.items()})
    plt.barh(list(F), list(F.values())); plt.xlabel("recovered fraction"); plt.savefig(f"figures/{pre}_recovery.png")

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
