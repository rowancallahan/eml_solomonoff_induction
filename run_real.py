"""Real datasets (OpenML-CTR23, UCI, PMLB black-box): v2 vs PySR, Operon, lasso, GBM. usage: python run_real.py >> results/real_paper.jsonl   (SHARD=k/n; BUDGET s per search baseline)
Protocol: <= NMAX rows (seed 0); main input = feature with the largest |corr| with y; the lower 70% of its range is the training pool (80/20 random split: train / in-range test),
the upper 30% is the extrapolation test. R2 = 1 - mse / var(y_test) on the (noisy) real target. size = equation size (v2 nodes + roots, PySR complexity, Operon length, lasso non-zeros, GBM leaves)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, signal, numpy as np, pandas as pd
import bench_unified as U, graph_eml as G, data_papers as D
NMAX, BUDGET, V2MAX = 1500, int(os.environ.get("BUDGET", 30)), 900; emit = U.emit  # V2MAX: wall limit per v2 fit (reported as a timeout row)
CTR = "abalone airfoil_self_noise concrete_compressive_strength grid_stability kin8nm pumadyn32nh cpu_activity white_wine red_wine california_housing energy_efficiency QSAR_fish_toxicity space_ga forest_fires physiochemical_protein naval_propulsion_plant".split()
def names():
    ok = [n for n in D.BB if (m := D.load(f"pmlb_{n}")[3]) and 300 <= m["n"] and m["p"] <= 20 and n not in D.NAN]; rng = np.random.default_rng(0)
    return [f"ctr23_{n}" for n in CTR] + ["uci_yacht", "uci_auto_mpg"] + [f"pmlb_{n}" for n in rng.choice(ok, 10, replace=False)]
def split(X, y):
    rng = np.random.default_rng(0); i = rng.permutation(len(y))[:NMAX]; X, y = X[i], y[i]; X = X[:, X.std(0) > 0]; j = int(np.argmax(np.abs([np.corrcoef(X[:, k], y)[0, 1] for k in range(X.shape[1])])))
    v = np.unique(X[:, j]); cum = np.array([(X[:, j] <= u).mean() for u in v]); cut = v[np.argmin(np.where(cum < 1, abs(cum - .7), 9))]  # ties: the cut is a data value, so the split fraction is nearest .7 with a non-empty upper part
    low = np.flatnonzero(X[:, j] <= cut); ex = np.flatnonzero(X[:, j] > cut); low = rng.permutation(low); k = int(.8 * len(low))
    return X, y, j, low[:k], low[k:], ex
r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / np.var(y))
def v2(X, y): g, d = U.fit(X, y, "normal"); st = d["st"]; return (lambda A: U.pred(st, A)), sum(len(G.nodes(e)) for e in st.trees) + len(st.trees) + st.top, U.key(st)
def pysr(X, y):
    from pysr import PySRRegressor
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=BUDGET, parallelism="serial", deterministic=True, random_state=0, verbosity=0, progress=False).fit(X, y)
    return m.predict, int(m.get_best()["complexity"]), str(m.get_best()["equation"])
def operon(X, y):
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=BUDGET, n_threads=1, random_state=0, model_selection_criterion="mean_squared_error").fit(X, y)
    return o.predict, int(o.model_.Length), o.get_model_string(o.model_, 4)
def lasso(X, y):
    from sklearn.linear_model import LassoCV; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    m = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X, y); return m.predict, int((m[-1].coef_ != 0).sum()) + 1, ""
def gbm(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(random_state=0).fit(X, y); return m.predict, int(sum(t[0].nodes["is_leaf"].sum() for t in m._predictors)), ""
def _t(*a): raise TimeoutError
if __name__ == "__main__":
    signal.signal(signal.SIGALRM, _t)
    for name in U.shard(names()):
        X, y, j, tr, te, ex = split(*D.load(name)[:2])
        for meth, f in (("v2", v2), ("pysr", pysr), ("operon", operon), ("lasso", lasso), ("gbm", gbm)):
            t0 = time.time(); signal.alarm(V2MAX if meth == "v2" else 0)
            try: pr, size, eq = f(X[tr], y[tr])
            except TimeoutError: signal.alarm(0); emit(dict(dataset=name, method=meth, timeout=V2MAX, n_train=len(tr), p=X.shape[1])); continue
            signal.alarm(0); p_in, p_ex = np.asarray(pr(X[te]), float), np.asarray(pr(X[ex]), float)
            emit(dict(dataset=name, method=meth, n=len(y), p=X.shape[1], main=int(j), n_train=len(tr), n_ex=len(ex), r2_in=r2(y[te], p_in), r2_ex=r2(y[ex], p_ex), size=size, secs=time.time() - t0, eq=eq[:200]))
