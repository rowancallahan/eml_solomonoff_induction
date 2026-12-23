"""Tables and causes from results/real_cv/*.jsonl. usage: python real_cv_report.py table | causes
Score of a fit: squared error on its test rows / squared error of the training median there, at most 1 (failed or non-finite: 1); `mae` the same for absolute error. Per set: mean over the folds (f) or the extrapolation splits (e).
Paired difference ours - other: 95% interval over sets (bootstrap of sets, 10,000 draws), since folds of one set share rows.
causes: what a correction fitted on OUR TRAINING residuals only removes from our TEST squared error, in units of the median's error; positive = that part was missing from the equation."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import warnings; warnings.filterwarnings("ignore"); os.environ["PYTHONWARNINGS"] = "ignore"
import sys, json, glob, collections, numpy as np, real_cv as R
from multiprocessing import Pool
FIRST = ("grid-mae-b", "trig-pysr-b", "trig-operon-b")  # runs of the same fit on two hosts: the first file named here counts (fixed before any was read; grid-mae's speed was the steadier one), other files come before these
def rows():
    fs = sorted(glob.glob("results/real_cv/*.jsonl"), key=lambda f: (FIRST.index(b) if (b := os.path.basename(f)[:-6]) in FIRST else -1, f)); D = {}
    for r in (r for f in fs for r in map(json.loads, open(f))): D.setdefault((r["dataset"], r["split"], r["method"]), r)
    return list(D.values())
def cell(a):
    (n, s), L = a; X, y, Z, z = R.split(n, s); b = np.median(y); d2, d1 = np.mean((z - b) ** 2), np.mean(np.abs(z - b)); O = {}
    for r in L:
        names = dict(operon=("operon_length", "operon_bic", "operon_mdl"), pysr=("pysr", "pysr_pick")).get(r["method"], (r["method"],))
        for m in names:
            e = np.array(r["out"][m]["pred"]) - z if r["status"] == "ok" else np.full(len(z), np.nan); ok = np.isfinite(e).all(); O[m] = dict(mse=min(1, np.mean(e ** 2) / d2) if ok else 1., mae=min(1, np.mean(np.abs(e)) / d1) if ok else 1., raw=np.mean(e ** 2) / d2 if ok else np.inf, fail=not ok, size=r["out"][m].get("size") if r["status"] == "ok" else None)
    return n, s, O
def cells():
    G = collections.defaultdict(list); [G[r["dataset"], r["split"]].append(r) for r in rows()]
    with Pool(4) as P: return P.map(cell, G.items(), chunksize=4)
def table():
    C = cells(); M = list(dict.fromkeys(m for _, _, O in C for m in O)); rng = np.random.default_rng(0)
    for k, t in (("f", "In-range, 5 folds"), ("e", "Extrapolation, 3 splits")):
        S = {}  # (set, method, measure) -> mean over splits; only splits that every method has
        for n in R.NAMES:
            Q = [O for q, s, O in C if q == n and s[0] == k and len(O) == len(M)]
            if len(Q) == (5 if k == "f" else 3): S[n] = {(m, c): np.mean([O[m][c] for O in Q]) for m in M for c in ("mse", "mae")} | {(m, "fail"): sum(O[m]["fail"] for O in Q) for m in M} | {(m, "over"): sum(O[m]["raw"] > 1 for O in Q) for m in M} | {(m, "sd"): np.std([O["ours"]["mse"] - O[m]["mse"] for O in Q], ddof=1) / len(Q) ** .5 for m in M}
        N = list(S); B = rng.integers(0, len(N), (10000, len(N)))
        print(f"\n### {t} ({len(N)} sets)\n\n| method | squared error | absolute error | ours - it, squared error [95%] | absolute error [95%] | sets ours better / worse by > .02 | worse than the median (splits) | failed |\n|---|---|---|---|---|---|---|---|")
        for m in sorted(M, key=lambda m: np.mean([S[n][m, "mse"] for n in N])):
            D = {c: np.array([S[n]["ours", c] - S[n][m, c] for n in N]) for c in ("mse", "mae")}; ci = lambda d: "" if m == "ours" else f"{d.mean():+.3f} [{np.quantile(d[B].mean(1), .025):+.3f}, {np.quantile(d[B].mean(1), .975):+.3f}]"
            print(f"| {m} | {np.mean([S[n][m, 'mse'] for n in N]):.3f} | {np.mean([S[n][m, 'mae'] for n in N]):.3f} | {ci(D['mse'])} | {ci(D['mae'])} | {(D['mse'] < -.02).sum()} / {(D['mse'] > .02).sum()} | {sum(S[n][m, 'over'] for n in N)} | {sum(S[n][m, 'fail'] for n in N)} |")
        A = [m for m in ("operon_length", "pysr_pick", "lasso", "ridge", "linear", "gbm", "tabpfn") if m in M]; print(f"\nPer set: ours, and ours - other with its standard error over splits (squared error)\n\n| set | ours | " + " | ".join(A) + " |\n|---|---|" + "---|" * len(A))
        for n in N: print(f"| {n} | {S[n]['ours', 'mse']:.3f} | " + " | ".join(f"{S[n]['ours', 'mse'] - S[n][m, 'mse']:+.3f} ({S[n][m, 'sd']:.3f})" for m in A) + " |")
def cause(r):
    from sklearn.linear_model import LassoCV; from sklearn.ensemble import HistGradientBoostingRegressor as H; from sklearn.preprocessing import SplineTransformer; from sklearn.linear_model import RidgeCV; from scipy.optimize import least_squares
    import rand_diag as RD, model as MD; np.seterr(all="ignore"); X, y, Z, z = R.split(r["dataset"], r["split"]); o = r["out"]["ours"]; p, f = np.array(o["pred"]), np.array(o["fit"]); d2 = np.mean((z - np.median(y)) ** 2); e, t = y - f, z - p; g = lambda c: float((np.mean(t ** 2) - np.mean((t - c) ** 2)) / d2)
    gb = lambda A, b, A2, **k: H(random_state=0, learning_rate=.05, max_leaf_nodes=8, early_stopping=True, n_iter_no_change=15, max_iter=400, **k).fit(A, b).predict(A2); few = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) <= 10]
    lin = R.lin(LassoCV(cv=5, random_state=0)).fit(X, e).predict(Z); many = [j for j in range(X.shape[1]) if j not in few]
    lo, hi = X.min(0), X.max(0); spl = R.lin(SplineTransformer(n_knots=6, knots="quantile", extrapolation="constant")); spl.steps.append(("r", RidgeCV(alphas=np.logspace(-1, 5, 13)))); smooth = spl.fit(X, e).predict(np.clip(Z, lo, hi)) if many else 0 * z
    step, full = gb(X, e, Z, interaction_cst="no_interactions"), gb(X, e, Z)
    top, T = RD.parse(o["key"]); K = len(T); v = np.array(o["v"]); D = lambda A: MD.Model.design(None, T, v[1 + K:], A); A = D(X); sc = np.median(np.abs(e)) * 1.4826 + 1e-300; link = np.exp if top else (lambda q: q)
    rob = least_squares(lambda b: (link(A @ (b * w)) - y) / sc, v[:1 + K] / (w := 1 / (np.abs(A).max(0) + 1e-300)), loss="soft_l1", max_nfev=50).x * w if np.allclose(link(A @ v[:1 + K]), f, rtol=1e-6, atol=1e-6 * y.std()) else None
    R2 = 1 - 1 / np.maximum(np.diag(np.linalg.pinv(np.corrcoef(X.T) if X.shape[1] > 1 else np.eye(1)))[:], 1); q = np.sort(t ** 2)[::-1]
    return dict(dataset=r["dataset"], split=r["split"], mse=float(np.mean(t ** 2) / d2), linear=g(lin), smooth=g(smooth), step=g(step), full=g(full), robust=g(link(D(Z) @ rob) - p) if rob is not None else None, robust_mae=float((np.mean(np.abs(t)) - np.mean(np.abs(z - link(D(Z) @ rob)))) / np.mean(np.abs(z - np.median(y)))) if rob is not None else None,
                kurt=float(np.mean((e - e.mean()) ** 4) / np.var(e) ** 2 - 3), top1=float(q[:max(1, len(q) // 100)].sum() / q.sum()), overfit=float(np.mean(e ** 2) / np.mean((y - np.median(y)) ** 2)), maxR2=float(R2.max()), few=len(few), p=X.shape[1], K=K, used=len({int(a) for a in __import__("re").findall(r"x(\d+)", o["key"])}), late=r["secs_raw"] / (120 * r["host_factor"]), noise=o["noise"], expanded=o["expanded"])
def causes():
    J = [r for r in rows() if r["method"] == "ours" and r["split"][0] == "f" and r["status"] == "ok"]
    with Pool(4) as P: C = P.map(cause, J, chunksize=2)
    json.dump(C, open("results/real_cv_causes.json", "w")); print("| set | ours | in training | + linear | + smooth 1-D | + steps 1-D | + any interaction | robust: sq | robust: abs | excess kurtosis | worst 1% of rows | terms | inputs used / all | largest R2 among inputs | time used |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in R.NAMES:
        Q = [c for c in C if c["dataset"] == n]; a = lambda k: np.mean([c[k] for c in Q if c[k] is not None] or [np.nan])
        if Q: print(f"| {n} | {a('mse'):.3f} | {a('overfit'):.3f} | {a('linear'):+.3f} | {a('smooth'):+.3f} | {a('step'):+.3f} | {a('full'):+.3f} | {a('robust'):+.3f} | {a('robust_mae'):+.3f} | {a('kurt'):.1f} | {a('top1'):.2f} | {a('K'):.1f} | {a('used'):.1f} / {Q[0]['p']} | {a('maxR2'):.2f} | {a('late'):.2f} |")
if __name__ == "__main__": globals()[sys.argv[1]]()
