"""What do our equations miss? Corrections fitted to the TRAINING residuals of the stored equation (y scale), scored on the held-out rows of the same fold; nothing about our method changes. usage: python real_missed.py [SETS..]
curves: sum of smooth curves of single inputs; pairs: curves + smooth pair interactions; smooth: these + smooth interactions of any order (Gaussian processes, inputs by their normal scores, one length scale, weights and noise by maximum likelihood on 600 of the rows). stumps: boosted steps of single inputs; trees: boosting with interactions and steps (scikit-learn defaults, early stopping).
gap = error(ours) - error(TabPFN); share = part of the gap a correction recovers. Rows where our equation is not finite get the training mean first (`rows`). Time: seconds used / 110.4 reference seconds given."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, collections, numpy as np; from multiprocessing import get_context
SETS = "pmlb_574_house_16H ctr23_physiochemical_protein pmlb_547_no2 ctr23_california_housing ctr23_abalone ctr23_airfoil_self_noise".split()
def gp(A, r, B, kinds, n=600):  # kinds: how many of (curves, pairs, any order) are allowed
    from scipy.linalg import cho_factor, cho_solve; from scipy.optimize import minimize
    D = lambda U: ((U[:, None] - A[None]) ** 2); DA, DB = D(A), D(B); h = np.random.default_rng(0).permutation(len(r))[:n]; full, r0 = DA, r; p = A.shape[1]; best = (np.inf,); s = r.std(); r = r[h]; A = A[h]; DA = full[h][:, h]  # weights, noise and length scale from up to n rows, then all rows

    def K(d, l): k = np.exp(-d / (2 * l * l)); a = k.sum(2); return [a / p, (a * a - (k * k).sum(2)) / (p * (p - 1)), k.prod(2)][:kinds]
    for l in (.5, 1., 2., 4.):
        Q = K(DA, l)
        def f(q):
            w = np.exp(2 * q); M = sum(a * k for a, k in zip(w, Q)); M[np.diag_indices(len(r))] += w[-1]; c = cho_factor(M, lower=True); a = cho_solve(c, r / s); I = cho_solve(c, np.eye(len(r))); G = [((I * k).sum() - a @ k @ a) * v for v, k in zip(w, Q)] + [(np.trace(I) - a @ a) * w[-1]]; return a @ r / s / 2 + np.log(np.diag(c[0])).sum(), np.array(G)
        o = minimize(f, np.r_[np.full(kinds, -1.), -.2], jac=True, method="L-BFGS-B", bounds=[(-7, 2)] * kinds + [(-3, 1)], options=dict(maxiter=25))
        if o.fun < best[0]: best = o.fun, l, o.x
    _, l, q = best; r = r0; Q = K(full, l); w = np.exp(2 * q); M = sum(a * k for a, k in zip(w, Q)); M[np.diag_indices(len(r))] += w[-1]; return s * sum(a * k for a, k in zip(w, K(DB, l))) @ np.linalg.solve(M, r / s)
def job(a):
    n, R = a; np.seterr(all="ignore"); import real_cv as C; from scipy.stats import norm; from sklearn.ensemble import HistGradientBoostingRegressor as H; T = collections.Counter(); I = collections.defaultdict(list); P = {(r["split"], r["method"]): r for r in R}
    for f in range(5):
        X, y, Z, z = C.split(n, f"f{f}"); r = P[f"f{f}", "ours"]; o = r["out"]["ours"]; p, e = np.array(o["pred"], float), y - np.array(o["fit"], float); assert np.isfinite(e).all(); bad = ~np.isfinite(p); T["rows"] += int(bad.sum()); p[bad] = y.mean(); u = X.std(0) > 0; X, Z = X[:, u], Z[:, u]
        g = lambda V: np.column_stack([norm.ppf(np.clip((np.searchsorted(s := np.sort(c), v, "left") + np.searchsorted(s, v, "right")) / 2 / len(c), .5 / len(c), 1 - .5 / len(c))) for c, v in zip(X.T, V.T)]); A, B = g(X), g(Z); m = e.mean(); q = dict(ours=p, tabpfn=np.array(P[f"f{f}", "tabpfn"]["out"]["tabpfn"]["pred"]), boosting=np.array(P[f"f{f}", "gbm"]["out"]["gbm"]["pred"]))
        for k, name in enumerate(("curves", "pairs", "smooth"), 1): q[name] = p + m + gp(A, e - m, B, k)
        q["stumps"] = p + H(max_leaf_nodes=2, max_iter=500, early_stopping=True, random_state=0).fit(X, e).predict(Z); q["trees"] = p + H(early_stopping=True, random_state=0).fit(X, e).predict(Z)
        b = float(((z - y.mean()) ** 2).sum()); T["base"] += b; [T.update({k: float(((v - z) ** 2).sum())}) for k, v in q.items()]; I["time"].append(r["secs_raw"] / r["host_factor"] / 110.4); I["terms"].append(o["K"]); I["size"].append(o["size"]); I["sweeps"].append("+".join(map(str, o["sweeps"]))); I["scored"].append(o["n_scored"])
    return n, {k: v / T["base"] for k, v in T.items() if k not in ("base", "rows")}, T["rows"], dict(I)
if __name__ == "__main__":
    import real_cv_report as V; G = collections.defaultdict(list); N = sys.argv[1:] or SETS; [G[r["dataset"]].append(r) for r in V.rows() if r["dataset"] in N and r["split"][0] == "f" and r["method"] in ("ours", "tabpfn", "gbm") and r["status"] == "ok"]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as Q: E = Q.map(job, [(n, G[n]) for n in N], chunksize=1)
    json.dump(E, open("results/real_missed.json", "w")); K = ("curves", "pairs", "smooth", "stumps", "trees"); print("| set | ours | TabPFN | " + " | ".join(K) + " | rows repaired | terms | time used | sweeps |\n|---|---|---|" + "---|" * 9)
    for n, e, b, I in E: g = e["ours"] - e["tabpfn"]; print(f"| {n} | {e['ours']:.3f} | {e['tabpfn']:.3f} | " + " | ".join(f"{e[k]:.3f} ({(e['ours'] - e[k]) / g:.0%})" for k in K) + f" | {b} | {np.mean(I['terms']):.1f} | {', '.join(f'{t:.2f}' for t in I['time'])} | {', '.join(I['sweeps'])} |")
    m = {k: np.mean([e[k] for _, e, _, _ in E]) for k in ("ours", "tabpfn", *K)}; print("| mean | " + " | ".join(f"{m[k]:.3f}" + (f" ({(m['ours'] - m[k]) / (m['ours'] - m['tabpfn']):.0%})" if k in K else "") for k in m) + " | | | | |")
