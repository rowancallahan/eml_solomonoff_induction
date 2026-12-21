"""graph-v2 and baselines on the paper ground-truth sets. usage: python run_paper.py susie|nguyen|sindy [method] >> results/paper_*.jsonl   (SHARD=k/n)
Noise: v2 uses the generating noise (normal); y gets 1% noise (sd = 1% rms) for nguyen / sindy as in bench_unified.ode. Baselines (nguyen): Operon, gplearn, BUDGET s each, 1 thread.
Baseline 'recovered' = max |model - truth| < 1e-2 max|truth| on the noiseless test grid (numeric; no symbolic check)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, json, itertools, numpy as np, sympy as sp
import bench_unified as U, baselines_fm as B, data_papers as D, graph_eml as G, bl_ref as BR
BUDGET = int(os.environ.get("BUDGET", 30)); emit, shard = U.emit, U.shard
r2 = lambda f, p: float(1 - np.mean((f - p) ** 2) / np.var(f))
num = lambda f, p: bool(np.abs(p - f).max() < 1e-2 * np.abs(f).max())  # the baselines' numeric criterion
def grid(X, n=1000, seed=1):  # test grid: box of the training inputs (nguyen) , noiseless
    rng = np.random.default_rng(seed); return rng.uniform(X.min(0), X.max(0), (n, X.shape[1]))
def truth_fn(t, p): xs = sp.symbols(f"x0:{p}"); return sp.lambdify(xs, sp.sympify(t, locals=dict(zip(map(str, xs), xs))), "numpy")
def gp(X, y, seed):
    from gplearn.genetic import SymbolicRegressor
    g = SymbolicRegressor(population_size=500, generations=1, function_set=("add", "sub", "mul", "div", "sin", "cos", "log", "sqrt"), parsimony_coefficient=.01, warm_start=True, random_state=seed)
    t0, k = time.time(), 0
    while time.time() - t0 < BUDGET: k += 1; g.set_params(generations=k); g.fit(X, y)
    return g.predict
def pysr(X, y, seed):  # reference PySR (pip), same operators as bl_ref's classic run, BUDGET s wall, serial
    from pysr import PySRRegressor
    return PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=BUDGET,
                         parallelism="serial", deterministic=True, random_state=seed, verbosity=0, progress=False).fit(X, y).predict
def op(X, y, seed): return B.m_operon(X, y, seed)[1]  # baselines_fm default: <= 500k evaluations (a few s)
def op30(X, y, seed):  # same symbols, no evaluation cap, BUDGET s wall (equal to gplearn)
    from pyoperon.sklearn import SymbolicRegressor
    return SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=BUDGET, n_threads=1, random_state=seed,
                           model_selection_criterion=os.environ.get("CRIT", "minimum_description_length")).fit(X, y).predict  # CRIT=mean_squared_error: the final model is the best-MSE one
def nguyen(method="v2", seeds=(0, 1, 2)):
    for k, seed in shard(itertools.product(range(1, 13), seeds)):
        X, y0, t = D.gen(f"nguyen{k}"); rng = np.random.default_rng(seed); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * rng.standard_normal(len(y0))
        Xg = grid(X); fg = truth_fn(t, X.shape[1])(*Xg.T); ex = dict(target=f"nguyen{k}", truth=t, seed=seed, p=X.shape[1], method=method)
        if method == "v2": U.row("nguyen", X, y, "normal", Xg, fg, 1e-6, ex, post=lambda g, o: dict(r2_test=r2(fg, U.pred(g["st"], Xg)), numeric_ok=num(fg, U.pred(g["st"], Xg))), seed=seed)
        else:
            t0 = time.time(); pr = dict(gplearn=gp, operon=op, operon30=op30, pysr=pysr)[method](X, y, seed); p = np.asarray(pr(Xg), float)
            emit(ex | dict(secs=time.time() - t0, r2_test=r2(fg, p), recovered=bool(np.abs(p - fg).max() < 1e-2 * np.abs(fg).max())))
def sindy(noise=.01):
    for name in shard(os.environ.get("SYS", "lorenz lotka_volterra roessler michaelis_menten").split()):
        X, Y, T = D.gen(name); idx = np.random.default_rng(0).permutation(len(X)); tr = idx[:min(1000, len(X) // 2)]; te = idx[len(tr):len(tr) + 2000]; rng = np.random.default_rng(0)
        for i, t in enumerate(T):
            y = Y[tr, i] + noise * Y[:, i].std() * rng.standard_normal(len(tr)); fg = Y[te, i]
            U.row("sindy", X[tr], y, "normal", X[te], fg, 1e-6, dict(target=f"{name}: dx{i}/dt = {t}", system=name, seed=0, p=X.shape[1], method="v2"), post=lambda g, o: dict(r2_test=r2(fg, U.pred(g["st"], X[te])), numeric_ok=num(fg, U.pred(g["st"], X[te]))))
def susie(method="v2"):  # v2 | v2long (4 chains, 3x sweeps, no early stop) | susier (susieR L=10, PIP > .5) | boom (BoomSpikeSlab, prob > .5); reference R packages via bl_ref
    for k in shard([0, 1]):
        X, y, b, m = D.load(f"susie_trait{k}"); S = set(m["causal"]); t0 = time.time(); ex = dict(trait=k, truth=sorted(S), p=X.shape[1], N=len(y), method=method)
        if method == "v2": g, _ = U.fit(X, y, "normal")
        if method == "v2long":
            t0 = time.time(); mo, tr = G.run(X, y, "normal", 4, betas=(1.,), mv=dict(informed=1.), stop=None, level=G.LIN, sweeps=120); st = mo.polish(max(mo.cache.values(), key=lambda s: s.lp)); fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))
            g = dict(st=st, secs=time.time() - t0, mass=None, chains_agree=float(np.mean([fam(max(set(t_[len(t_) // 2:]), key=t_[len(t_) // 2:].count)) == fam(st) for t_ in tr])), chain_best=[round(max(s.lp for s in t_), 2) for t_ in tr])
        if method.startswith("v2"):
            st = g["st"]; leaves = [e[1] for e in st.trees if e[0] == "x"]; sel = set(leaves)
            emit(ex | dict(support=sorted(leaves), other_roots=[G.show(e) for e in st.trees if e[0] != "x"], exact=sel == S and len(leaves) == len(st.trees), tp=len(sel & S), fp=len(sel - S), secs=g["secs"], key=U.key(st), mass=g["mass"], chains_agree=g["chains_agree"], chain_best=g["chain_best"], lp=st.lp))
        else:
            sel, _ = BR.fit(method if method == "boom" else "susier", X, y); sel = set(sel.tolist())
            emit(ex | dict(support=sorted(sel), exact=sel == S, secs=time.time() - t0, tp=len(sel & S), fp=len(sel - S)))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
