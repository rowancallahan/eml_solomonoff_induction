"""Linear truths only: is the fit close to the lowest held-out MAE, in every regime? Development seeds 700,000-719,999.
usage: python core_linear.py list [OFFSET SEEDS]   -> every dataset id "cell seed" (default 700000 5; fresh check: 710000 3)
       python core_linear.py run CELL SEED METHOD  -> one JSON row (METHOD: base = all baselines, graph = graph_eml.fast, lin = linear.fit); 600 reference seconds of CPU time (one thread), then killed; HOST = this host's seconds per reference second
SNR = var(signal) / var(noise). mae = held-out error against the noiseless mean, maey = against noisy y; both also given for the training median ("med").
Cells: every factor varied one at a time from BASE, then two-level corners. s = nonzero coefficients (s = p: dense)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, signal, itertools, subprocess, tempfile, warnings, numpy as np
BASE = dict(n=100, p=500, s=5, snr=5, x="ind", b="eq", e="norm"); FAC = float(os.environ.get("HOST", 1)); FMAX = 200
ONE = dict(n=[50, 200, 1000], p=[5, 20, 100, 1000, 5000], s=[0, 1, 3, 10, 20, 40], snr=[.5, 1, 2, 20], x=["ar.5", "ar.9", "dup"], b=["decade"], e=["t3", "het"])
CELLS = [BASE] + [BASE | {k: v} for k, vs in ONE.items() for v in vs] + [BASE | dict(n=n, p=p, s=p, snr=r) for n, p, r in [(100, 50, 5), (100, 50, 1), (50, 100, 5), (100, 100, 1), (1000, 100, 1), (200, 20, .5), (50, 20, 1)]]
CELLS += [BASE | dict(n=n, p=p, s=s, snr=r, x=x) for n, p, s, r, x in itertools.product((50, 200), (100, 1000), (3, 20), (1, 5), ("ind", "ar.9"))]
CELLS += [BASE | dict(n=n, p=p, s=s, snr=r, x=x, b=b) for n, p, s, r, x, b in [(1000, 5000, 40, 5, "ind", "eq"), (1000, 5000, 40, 1, "ar.9", "decade"), (200, 500, 40, 5, "ind", "eq"), (1000, 1000, 40, 1, "dup", "decade"), (50, 5000, 3, 5, "ar.9", "eq")]]
name = lambda c: "_".join(f"{k}{c[k]}" for k in BASE); CELLS = {name(c): c for c in CELLS}
def design(rng, n, p, x):
    Z = rng.standard_normal((n, p))
    if x.startswith("ar"):
        r = float(x[2:])
        for j in range(1, p): Z[:, j] = r * Z[:, j - 1] + np.sqrt(1 - r * r) * Z[:, j]
    if x == "dup": Z = Z[:, np.arange(p) // 5 * 5] + .1 * rng.standard_normal((n, p))  # blocks of 5 near copies: correlation .99
    assert x in ("ind", "dup") or x.startswith("ar"); return Z
def sim(c, seed, nt=2000):
    assert 700_000 <= seed < 720_000, seed  # 700,000-709,999: development; 710,000-719,999: fresh check seeds for step 3
    rng = np.random.default_rng(seed); n, p, s = c["n"], c["p"], c["s"]; X = design(rng, n + nt, p, c["x"]); beta = np.zeros(p)
    S = rng.choice(p, s, replace=False); beta[S] = rng.choice([-1, 1], s) * (1 if c["b"] == "eq" else 10 ** rng.uniform(-1, 0, s)); f = 1 + X @ beta
    e = dict(norm=lambda: rng.standard_normal(n + nt), t3=lambda: rng.standard_t(3, n + nt) / np.sqrt(3), het=lambda: rng.standard_normal(n + nt) * (h := np.exp(X[:, 0] - 1)))[c["e"]]()  # E exp(2 x - 2) = 1
    y = f + (f.std() / np.sqrt(c["snr"]) if s else 1.) * e; assert np.isfinite(y).all() and (beta != 0).sum() == s; return X[:n], y[:n], X[n:], y[n:], f[n:], beta
def score(pred, yt, ft, beta, bh=None):  # bh: coefficients of a method that selects
    r = dict(mae=np.abs(pred - ft).mean(), maey=np.abs(pred - yt).mean()); assert np.isfinite(pred).all()
    if bh is not None: H, T = np.flatnonzero(bh), np.flatnonzero(beta); r |= dict(tp=len(set(H) & set(T)), fp=len(set(H) - set(T)), fn=len(set(T) - set(H)), exact=set(H) == set(T), coef={int(j): float(f"{bh[j]:.4g}") for j in H[:FMAX]})
    return r
SUSIE = """suppressMessages(library(susieR)); a <- commandArgs(TRUE); n <- as.integer(a[2]); p <- as.integer(a[3]); f <- file(a[1], "rb"); X <- matrix(readBin(f, "double", n * p), n, p); y <- readBin(f, "double", n)
m <- susie(X, y, L = min(50, p)); cs <- sapply(m$sets$cs, function(s) s[which.max(m$pip[s])]); cat(sprintf("%.10g", as.numeric(coef(m))), "\n"); cat(unlist(cs), "\n")"""
def susie(X, y):
    with tempfile.NamedTemporaryFile() as f:
        np.r_[X.T.ravel(), y].tofile(f.name); o = subprocess.run(["Rscript", "-e", SUSIE, f.name, *map(str, X.shape)], capture_output=True, text=True, check=True).stdout.split("\n")
    b = np.array(o[0].split(), float); assert len(b) == X.shape[1] + 1; return b, [int(i) - 1 for i in o[1].split()]
def baselines(X, y, Xt, S):
    from sklearn.linear_model import LassoCV, ElasticNetCV, RidgeCV; warnings.filterwarnings("ignore"); n, p = X.shape; gr = True if n >= 1000 else "auto"; sd = X.std(0); mu = X.mean(0); Z = (X - mu) / sd; cv = np.random.default_rng(0).permutation(n) % 5; cv = [(np.flatnonzero(cv != k), np.flatnonzero(cv == k)) for k in range(5)]
    def ols(J): c = np.linalg.lstsq(np.c_[np.ones(n), X[:, J]], y, rcond=None)[0]; b = np.zeros(p); b[J] = c[1:]; return c[0], b
    out = lambda a, b: (a + Xt @ b, b); sk = lambda m: out(m.intercept_ - (m.coef_ / sd) @ mu, m.coef_ / sd); res = {}
    def go(k, f): t = time.time(); res[k] = (*f(), time.time() - t)
    go("med", lambda: (np.full(len(Xt), np.median(y)), None)); go("oracle", lambda: out(*ols(S)))
    if p < n - 1: go("ols", lambda: (out(*ols(np.arange(p)))[0], None))
    go("ridge", lambda: (sk(RidgeCV(np.logspace(-2, 6, 60)).fit(Z, y))[0], None)); go("lasso", lambda: sk(LassoCV(cv=cv, precompute=gr).fit(Z, y))); go("enet", lambda: sk(ElasticNetCV(l1_ratio=[.1, .5, .9], cv=cv, precompute=gr).fit(Z, y)))
    J = np.flatnonzero(res["lasso"][1]); J = J[np.argsort(-np.abs(res["lasso"][1] * sd)[J])][:n // 2]; go("lasso_ols", lambda: out(*ols(J)))
    def su(): b, cs = susie(X, y); h = np.zeros(p); h[cs] = b[1:][cs]; return b[0] + Xt @ b[1:], h
    go("susie", su); return res
def sparse(f, T):  # the equation with exactly the inputs T: posterior mean given S = T, no dense term, averaged over the slab scale -> (intercept, beta)
    m = f["m"]; q = m.grid(list(T))[0]; w = np.exp(q - q.max()); u = sum(v * m.coef((0, t), list(T)) for t, v in enumerate(w / w.sum())) / m.sd; return m.ym - m.mu @ u, u
def graph(X, y, Xt):
    import graph_eml as G, linear as L; t = time.process_time(); m, tr = G.fast(X, y, budget=300 * FAC); st = max(m.cache.values(), key=lambda s: s.lp); b = np.zeros(X.shape[1]); f = getattr(m, "linear", None); lin = f and m.beta
    if lin: b = f["one"]["beta"]
    else: b[[e[1] for e in st.trees if e[0] == "x"]] = [c for e, c in zip(st.trees, st.v[1:]) if e[0] == "x"]
    K = len(st.trees); eta = G.Model.design(None, st.trees, st.v[1 + K:], Xt) @ st.v[:1 + K]; pred = m.beta[0] + Xt @ m.beta[1] if lin else np.exp(eta) if st.top else eta; ex = dict(nonlinear=0 if lin else st.top + sum(e[0] != "x" for e in st.trees), expanded=bool(m.expanded), key="linear" if lin else ("exp: " if st.top else "") + " + ".join(map(G.show, st.trees)), v=[] if lin else [float(f"{c:.4g}") for c in st.v], lp=round(st.lp, 2))
    if f: ex |= dict(dense=round(f["dense"], 2), h=f["h"], logZ=round(f["logZ"], 2), gap=round(f["gap"], 3), steps=f["steps"], beyond=round(f["beyond"], 1), odds=round(min(f["odds"], 1e9), 1), k=float(f["pk"] @ np.arange(X.shape[1] + 1)), intercept=f["a"])
    t = time.process_time() - t; out = dict(graph=(pred, b, t))
    if f:
        ex["pip"] = {int(j): round(float(f["pip"][j]), 3) for j in np.argsort(-f["pip"])[:60] if f["pip"][j] > .02}
        for k, c in (("p50", .5), ("p75", .75)): a, u = sparse(f, np.flatnonzero(f["pip"] > c)); out[k] = (a + Xt @ u, u, t) if lin else out["graph"]  # the ONE sparse equation reported at this cut
        out["avg"] = (f["a"] + Xt @ f["beta"], f["beta"], t) if lin else out["graph"]; q = sorted(((L.logsumexp(q[:1]), L.logsumexp(q[1:]), S) for S, q in f["m"].seen.items()), key=lambda v: -max(v[:2]))[:100]
        ex["top"] = [[round(float(v[0]), 2), round(float(v[1]), 2), [int(j) for j in v[2]]] for v in q]; ex |= dict(one_dense=lin and f["one"]["dense"], one_size=len(f["one"]["S"]))  # the 100 best scored subsets: log posterior without / with the dense term
    return out, ex
def lin(X, y, Xt):  # the linear object alone (linear.py): the averaged equation, and the MAP equation
    import linear as L; t = time.process_time(); f = L.fit(X, y); t = time.process_time() - t; m = f["m"]; u = m.coef(f["h"], list(f["S"])) / m.sd; b = np.zeros(m.p); b[list(f["S"])] = u[list(f["S"])]
    return dict(avg=(f["a"] + Xt @ f["beta"], f["beta"] * (f["pip"] > .75), t), map=(m.ym + (Xt - m.mu) @ u, b, t)), dict(h=f["h"], lp=round(f["lp"], 2), logZ=round(f["logZ"], 2), gap=round(f["gap"], 3), steps=f["steps"], k=float(f["pk"] @ np.arange(m.p + 1)))
if __name__ == "__main__":
    if sys.argv[1] == "list": o, k = map(int, sys.argv[2:4] or (700_000, 5)); [print(n, o + 10 * i + s) for i, n in enumerate(CELLS) for s in range(k)]; sys.exit()
    n, seed, meth = sys.argv[2], int(sys.argv[3]), sys.argv[4]; c = CELLS[n]; X, y, Xt, yt, ft, beta = sim(c, seed); signal.setitimer(signal.ITIMER_PROF, 600 * FAC if meth != "base" else 0)
    r, ex = (baselines(X, y, Xt, np.flatnonzero(beta)), {}) if meth == "base" else globals()[meth](X, y, Xt)
    print(json.dumps(dict(cell=n, seed=seed, method=meth, **{k: score(p, yt, ft, beta, b) | dict(secs=round(t / FAC, 2)) for k, (p, b, t) in r.items()}, **ex), default=lambda o: o.item()))
