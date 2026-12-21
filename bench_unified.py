"""Benchmarks for the single graph model v2 (graph_eml.py). usage: python bench_unified.py SUITE [names...] > results/v2_SUITE.jsonl   (SHARD=k/n to split)
  check13 (steps 1-3: truth outscores the old MAP), mixcheck (MH is exact: visit frequency = posterior mass), sanity, linreg, classic, wide, autofe, single, ode.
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
    t = time.time(); m, tr = G.run(X, y, noise, **kw); st = m.polish(max(m.cache.values(), key=lambda s: s.lp)); lp = np.array([s.lp for s in m.cache.values()]); lp = lp[np.isfinite(lp)]
    half = [t_[len(t_) // 2:] for t_ in tr]; modal = [max(set(h), key=h.count) for h in half]; fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))  # snapped and free forms: one structure
    return dict(m=m, st=st, noise=noise, logZ=float(logsumexp(lp)), mass=float(np.exp(st.lp - logsumexp(lp))), visit=float(np.mean([fam(s) == fam(st) for h in half for s in h])),
                chains_agree=float(np.mean([fam(s) == fam(st) for s in modal])), chain_best=[round(max(s.lp for s in t_), 2) for t_ in tr], n_scored=len(m.cache), acc=m.acc, secs=time.time() - t)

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

def row(suite, X, y, noise, Xg, fg, tol, extra, **kw):
    g, d = fit(X, y, noise, **kw); out = dict(extra, suite=suite, noise=noise)
    for pre, r in (("", g), ("rule_", d)):
        ok, info = check(r, Xg, fg, tol); st = r["st"]
        out |= {pre + k: v for k, v in dict(recovered=ok, key=key(st), lp=round(st.lp, 2), K=len(st.trees), bits=round(float(G.bits(st.trees, X.shape[1])), 1), mass=round(r["mass"], 4), visit=round(r["visit"], 3),
                                            chains_agree=r["chains_agree"], logZ=round(r["logZ"], 2), secs=round(r["secs"], 1)).items()}
        if pre == "": out |= dict(equation=equation(st, X.shape[1]), refit=info, chain_best=r["chain_best"], n_scored=r["n_scored"], acc=r["acc"], pool=len(r["m"].pth))
    out["rule_noise"] = d["noise"]; emit(out); return g, d, out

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

def mixcheck(sweeps=3000):
    """MH exactness: one long cold chain per problem; visit frequency of the 6 most visited structures vs their posterior mass among all scored structures."""
    import bench_classic as BC
    rng = np.random.default_rng(0); Xl = rng.standard_normal((60, 3)); P = {"linear p=3, weak signal": (Xl, 1 + .35 * Xl[:, 0] + .25 * Xl[:, 1] + rng.standard_normal(60))}
    X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); P["Michaelis-Menten, N=40, 5% noise"] = (X, y)
    for name, (X, y) in P.items():
        for start in (0, 1):  # screen's best / empty graph
            m, tr = G.run(X, y, chains=2, betas=(1.,), sweeps=sweeps, steps=5, seed=start); h = tr[start][sweeps // 5:]; lp = np.array([s.lp for s in m.cache.values()]); Z = logsumexp(lp[np.isfinite(lp)])
            top = sorted(set(h), key=h.count)[::-1][:6]; fr = [h.count(s) / len(h) for s in top]; ms = [float(np.exp(s.lp - Z)) for s in top]
            emit(dict(suite="mixcheck", problem=name, start=("screen", "empty")[start], states=[key(s) for s in top], visit=np.round(fr, 3).tolist(), mass=np.round(ms, 3).tolist(), n_scored=len(m.cache), acc=m.acc))
            assert max(abs(a - b) for a, b in zip(fr, ms)) < .08, (name, fr, ms)

def classic(names=None, seeds=(0, 1, 2), lvls=(.01, .05)):
    import bench_classic as BC
    for name, lvl, seed in shard(itertools.product(names or list(BC.T), lvls, seeds)):
        X, y, Xg, fg = BC.data(name, lvl, seed); row("classic", X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed)

def wide(names=None, seeds=(0, 1, 2), noises=("rel", "abs")):
    import bench_wide as BW
    for name, nz, seed in shard(itertools.product(names or list(BW.T), noises, seeds)):
        X, y, Xg, fg = BW.data(name, nz, seed); row("wide", X, y, "lognormal" if nz == "rel" and y.min() > 0 else "normal", Xg, fg, 1e-8, dict(target=name, nz=nz, seed=seed, p=X.shape[1]), seed=seed)

def autofe(truths=("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "gravity", "single-exp"), seeds=(0, 1, 2)):
    import bench_autofe as BA
    for truth, seed in shard(itertools.product(truths, seeds)):
        X, y, Xt, ft, yt, fam, true = BA.sim(truth, 5, 1000, 10, seed); row("autofe", X, y, "lognormal" if fam == "lognormal" else "normal", Xt, ft, 1e-6, dict(target=truth, seed=seed, p=5, true=list(true["keys"])), seed=seed)

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
