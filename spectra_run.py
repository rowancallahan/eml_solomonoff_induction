"""The simulated correlated inputs of indep_prior.py through the package: today, background after, background in the search, small effects instead, ridge, lasso.   python spectra_run.py SETS SECONDS k/n > OUT"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, numpy as np, indep_prior as I, background as B, bench_unified as U, infer, model as M; from sklearn.linear_model import LassoCV
sets, secs = map(int, sys.argv[1:3]); k, n = map(int, sys.argv[3].split("/"))
for s, kind, noise in [(s, a, q) for s in range(100, 100 + sets) for a in ("spectra, 3 substances", "spectra, 3 inputs", "dense 0.9", "sparse 0.9") for q in (.1, .5)][k::n]:
    rng = np.random.default_rng([7_500_000 + s, I.KINDS.index(kind), int(noise * 10)]); X, f = I.data(kind, rng, 130, 2000); f = f / f[:130].std(); y = f[:130] + noise * rng.standard_normal(130); A, C, g = X[:130], X[130:], f[130:]; e = lambda q: float(min(1, np.mean((q - g) ** 2) / g.var())); P = dict(background=.5, g="hyper")
    o = U.fit1(A, y, "normal", budget=secs, seed=0); top, T, v = o["st"].top, o["st"].trees, o["st"].v; E = dict(today=e(U.pred(o["st"], C))); E["after"] = E["today"]
    if not top:
        b = B.Background(A, .5); L = []
        for a in (0., *M.BGRID): m = infer.Model(A, y, prior=dict(g="hyper")); b.whiten(m, a, y); l, v2, _ = m.fit(0, T, v[1 + len(T):]) if T else (m.score(0, []).lev, m.score(0, []).v, 0); L.append((l, a, v2))
        _, t, v2 = max(L, key=lambda q: q[0]); st = M.State(0, T, 0, 0, v2)
        if t: E["after"] = e(U.pred(st, C) + (C - b.mu) / b.sd / np.sqrt(b.ok.sum()) @ b.effects(t, y - U.pred(st, A)))
        E["t after"] = t
    r = B.fit1(A, y, budget=secs, prior=P, seed=0); E |= {"in the search": e(B.predict(r, C)), "t": r["t"], "terms": len(r["st"].trees), "terms today": len(T), "top": top}; d = infer.dense(M.Model(A, y)); E["instead"] = e(U.pred(d, C)) if d.lev > o["logZ"] else E["today"]
    Z = (A - A.mean(0)) / A.std(0); W = (C - A.mean(0)) / A.std(0); E["ridge"] = e(W @ I.coef("I", Z, y - y.mean()) + y.mean()); E["lasso"] = e(LassoCV(cv=5, alphas=60, max_iter=5000).fit(Z, y).predict(W)); print(json.dumps(dict(kind=kind, noise=noise, seed=s, **E)), flush=True)
