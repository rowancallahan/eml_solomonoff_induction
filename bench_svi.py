"""Benchmarks for svi_graph.py (NumPyro SVI on the graph_eml model).
usage: python bench_svi.py sanity|classic > results/svi_SUITE.jsonl     (SVI-snap alone, SVI-init + MCMC, MCMC alone)
       python bench_svi.py scale P1,P2,... SEEDS > results/svi_scale.jsonl   (sparse linear truth among p inputs; one subprocess per run for memory)
       python bench_svi.py plot                                              (figures/svi_scaling.png)
SVI snap = argmax of the guide, then greedy backward elimination of roots on the exact live-marginal log posterior (graph_eml.lm);
every number reported is the exact graph_eml score / refit of the snapped graph, never the relaxed ELBO."""
import sys, json, time, re, subprocess, resource, itertools, numpy as np
import graph_eml as G, svi_graph as S, bench_linreg as L
W, EMIT = (6, 3), lambda row: print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)

def graph(X, y, fam, widths, kmax, big=False):  # big: skip the p x p Gram matrix (only the pair move of the MCMC needs it)
    pre = (X.T - X.T.mean(1, keepdims=True), None) if big else None
    return G.Graph(X, y, widths=widths, kmax=kmax, fam=fam, pre=pre)

def score(g, R): g.R = list(R); g.refresh(); return g.lm()

def prune(g, st):  # greedy backward elimination of roots on the exact live-marginal log posterior
    g.set(st); R = [r for r, f in zip(g.R, g.Fr) if g.ok(f[None])[0]] or list(g.R)  # roots with non-finite / huge values go first
    while len(R) > 1:
        cur = score(g, R); c = [score(g, R[:k] + R[k + 1:]) for k in range(len(R))]; k = int(np.argmax(c))
        if not c[k] > cur: break
        R = R[:k] + R[k + 1:]
    score(g, R); return g.state()

def svi(X, y, fam, widths, kmax, big=False, **kw):
    g = graph(X, y, fam, widths, kmax, big); t = time.time(); st, P, sec = S.fit(g, np.log(y) if fam == "lognormal" else y, K=kmax, **kw)
    g.set(st); raw = (g.LL, list(g.R)); st = prune(g, st); return g, st, dict(secs=time.time() - t, step_secs=sec, raw_R=raw[1], raw_LL=raw[0])

def mcmc(X, y, fams, widths, kmax, sweeps, chains=2, init=None):
    t = time.time(); runs = {f: G.run(X, y, sweeps, chains, widths=widths, kmax=kmax, fam=f, init=init, seed=0)[0] for f in fams}
    f = max(runs, key=lambda f: max(d["lm"] for d in runs[f].values())); d = max(runs[f].values(), key=lambda d: d["lm"]); return f, d["state"], d["lm"], time.time() - t

def terms(g): return {re.sub(r"^neg\((.*)\)$", r"\1", g.expr(v, u)) for v, u in g.R}

def both(X, y, widths, kmax, steps, truth, ok, extra):
    """The three methods on one dataset. ok(g, state, fam) -> recovered (bool)."""
    fams = ("gaussian", "lognormal") if y.min() > 0 else ("gaussian",); S_ = {f: svi(X, y, f, widths, kmax, steps=steps) for f in fams}
    fam = max(S_, key=lambda f: S_[f][0].lm()); g, st, info = S_[fam]; secs = sum(v[2]["secs"] for v in S_.values()); g.set(st)
    EMIT(dict(extra, method="svi", fam=fam, recovered=bool(ok(g, st, fam)), key=g.key(), lm=g.lm(), LL=g.LL, secs=secs, step_secs=info["step_secs"]))
    f2, st2, lm2, t2 = mcmc(X, y, (fam,), widths, kmax, 20, init=st); g2 = graph(X, y, f2, widths, kmax)
    EMIT(dict(extra, method="svi+mcmc", fam=f2, recovered=bool(ok(g2, st2, f2)), key=(g2.set(st2), g2.key())[1], lm=lm2, secs=secs + t2))
    f3, st3, lm3, t3 = mcmc(X, y, fams, widths, kmax, 40); g3 = graph(X, y, f3, widths, kmax)
    EMIT(dict(extra, method="mcmc", fam=f3, recovered=bool(ok(g3, st3, f3)), key=(g3.set(st3), g3.key())[1], lm=lm3, secs=t3))

def sanity(seeds=range(3), steps=1500):  # must-pass cases of bench_unified.sanity
    cases = [("lin", p, dense) for p in (3, 5, 10) for dense in (False, True)] + [("allometric", 1, None), ("powlaw2", 2, None)]
    for (kind, p, dense), seed in itertools.product(cases, seeds):
        rng = np.random.default_rng([seed, p, int(bool(dense)), len(kind)])
        if kind == "lin":
            X = rng.standard_normal((200, p)); beta = np.where(np.arange(p) < (p if dense else min(3, p)), rng.choice([-1, 1], p) * rng.uniform(.5, 2, p), 0)
            y = 1 + X @ beta + rng.standard_normal(200); true = {f"x{j + 1}" for j in np.flatnonzero(beta)}
        else:
            X = rng.uniform(.5, 50, (200, 1)) if p == 1 else rng.uniform(.5, 5, (200, 2)); a = [.75] if p == 1 else [1.5, -.5]
            y = 3.4 * np.prod(X ** a, 1) * np.exp(.05 * rng.standard_normal(200)); true = {f"ln(x{j + 1})" for j in range(p)}
        both(X, y, W, p + 2, steps, true, lambda g, st, fam: (g.set(st), terms(g) == true)[1], dict(suite="sanity", case=f"{kind} p={p} dense={dense}", seed=seed))

CLASSIC = ("kinetic m v^2/2", "gravity G m1 m2/r^2", "ideal gas n R T/V", "allometric 3.4 M^0.75", "Michaelis-Menten 2 S/(0.5 + S)")
def classic(seeds=(0,), steps=3000):
    import bench_unified as BU, bench_classic as BC
    for name, seed in itertools.product(CLASSIC, seeds):
        X, y, Xg, fg = BC.data(name, .01, seed)
        def ok(g, st, fam): return BU.check(dict(g=g, state=st, at=dict(A=None, bits=(), names=(), spec=[], secs=0.), th=np.zeros(0), fam=fam), Xg, fg, 1e-6)[0]
        both(X, y, W, 4, steps, None, ok, dict(suite="classic", case=name, seed=seed))

def one(p, seed, N=300, steps=3000, widths=(8, 4), K=6):  # sparse linear truth: 3-5 inputs among p
    rng = np.random.default_rng([seed, p]); k = 3 + seed % 3; true = sorted(rng.choice(p, k, replace=False)); X = rng.standard_normal((N, p))
    beta = rng.choice([-1, 1], k) * rng.uniform(1, 2, k); y = 1 + X[:, true] @ beta + .5 * rng.standard_normal(N)
    g, st, info = svi(X, y, "gaussian", widths, K, big=True, steps=steps, m=None if p <= 100 else 2048); g.set(st)
    sel = lambda R: {int(j) for v, u in R for j in [v - g.nc] if g.nc <= v < g.nc + p}; found, raw = sel(g.R), sel(info["raw_R"]); T = set(map(int, true))
    EMIT(dict(suite="scale", p=p, seed=seed, k_true=k, tp=len(found & T), fp=len(found - T), tp_raw=len(raw & T), fp_raw=len(raw - T), key=g.key(), LL=g.LL,
              secs=info["secs"], step_secs=info["step_secs"], rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20))

def lasso(ps=(100, 1000, 10000, 50000), seeds=(0, 1, 2), N=300):  # baseline on the identical data: LassoCV (3-fold)
    from sklearn.linear_model import LassoCV
    for p, seed in itertools.product(ps, seeds):
        rng = np.random.default_rng([seed, p]); k = 3 + seed % 3; true = set(map(int, rng.choice(p, k, replace=False))); X = rng.standard_normal((N, p))
        beta = rng.choice([-1, 1], k) * rng.uniform(1, 2, k); y = 1 + X[:, sorted(true)] @ beta + .5 * rng.standard_normal(N)
        t = time.time(); f = set(map(int, np.flatnonzero(LassoCV(cv=3, alphas=30).fit(X, y).coef_)))
        EMIT(dict(suite="lasso", p=p, seed=seed, k_true=k, tp=len(f & true), fp=len(f - true), secs=time.time() - t))

def est(g, X, y, p):  # coefficients of the snapped graph: refit y on the linear roots (+ the first mul(x_a, x_b) root), for bench_linreg.score
    lin, prod = [], []
    for v, u in g.R:
        e = g.expr(v, u); a, b = re.fullmatch(r"(?:neg\()?x(\d+)\)?", e), re.fullmatch(r"mul\(x(\d+), x(\d+)\)", e)
        if a: lin.append(int(a[1]) - 1)
        if b: prod.append((int(b[1]) - 1, int(b[2]) - 1))
    lin = sorted(set(lin)); c = np.linalg.lstsq(np.column_stack([np.ones(len(y))] + [X[:, j] for j in lin] + [X[:, i] * X[:, j] for i, j in prod[:1]]), y, rcond=None)[0]
    bh = np.zeros(p); bh[lin] = c[1:1 + len(lin)]; return bh, (prod[0] + (c[-1],) if prod else None)

def reg(p, seed, N=2000, k=None, inter=False, mc=True, steps=2000, nsvi=300):
    """bench_linreg regime: SVI on the first nsvi rows (cost), snap + prune scored on all N; then SVI-init + MCMC (20 sweeps, 1 chain) if mc."""
    X, y, _, _, beta, gamma = L.sim(p, seed, N, k, inter, Nt=10); K = int((beta != 0).sum()) + 3; W2 = (8, 4); ex = dict(suite="linreg", p=p, seed=seed, N=N, inter=inter)
    gs = graph(X[:nsvi], y[:nsvi], "gaussian", W2, K, big=True); t = time.time(); st, _, _ = S.fit(gs, y[:nsvi], K=K, steps=steps, m=None if p <= 250 else 2048, seed=seed)
    gf = graph(X, y, "gaussian", W2, K, big=not mc); st = prune(gf, st); t1 = time.time() - t
    EMIT(dict(ex, method="svi", secs=t1, rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, **L.score(beta, *est(gf, X, y, p)[:1], gamma, est(gf, X, y, p)[1])))
    if mc:
        t = time.time(); out, _ = G.run(X, y, 20, 1, widths=W2, kmax=K, init=st, seed=seed); gf.set(max(out.values(), key=lambda d: d["lm"])["state"])
        EMIT(dict(ex, method="svi+mcmc", secs=t1 + time.time() - t, **L.score(beta, *est(gf, X, y, p)[:1], gamma, est(gf, X, y, p)[1])))

def scale(ps, seeds):
    for p, seed in itertools.product(ps, seeds): subprocess.run([sys.executable, __file__, "one", str(p), str(seed)], check=True)

def plot():
    import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [json.loads(l) for f in sorted(glob.glob("results/svi_scale*.jsonl")) for l in open(f)]; ps = sorted({r["p"] for r in R}); by = lambda p, k: np.array([r[k] for r in R if r["p"] == p], float)
    ys = [("support recovered (tp / k_true)", lambda p: by(p, "tp") / by(p, "k_true")), ("false positives (after prune)", lambda p: by(p, "fp")),
        ("false positives (raw snap)", lambda p: by(p, "fp_raw")), ("minutes", lambda p: by(p, "secs") / 60), ("peak RSS (GB)", lambda p: by(p, "rss_gb"))]
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.4))
    for a, (t, f) in zip(ax, ys):
        for p in ps: a.scatter([p] * len(f(p)), f(p), c="C0", alpha=.6)
        a.plot(ps, [f(p).mean() for p in ps], "C0-"); a.set_xscale("log"); a.set_title(t, fontsize=10); a.set_xlabel("p inputs")
    plt.tight_layout(); plt.savefig("figures/svi_scaling.png", dpi=130)

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "reg": reg(int(sys.argv[2]), int(sys.argv[3]), **eval(sys.argv[4]) if len(sys.argv) > 4 else {})
    elif c == "one": one(int(sys.argv[2]), int(sys.argv[3]))
    elif c == "scale": scale([int(v) for v in sys.argv[2].split(",")], range(int(sys.argv[3])))
    else: globals()[c]()
