"""Reference lines, not rivals, as rows for family_grade.py: least squares on the true terms and on the detectable ones, the training mean; for FAMILY=family_dense: ridge (penalty by 5-fold cross-validation, standardized inputs) and floor_bayes, the best predictor for somebody who knows the large terms' form, which inputs carry, and both variances.  usage: family_floor.py FIRST N OUT.jsonl"""
import sys, os, json, importlib, numpy as np
NAME = os.environ.get("FAMILY", "family"); F = importlib.import_module(NAME)
def ridge(X, y, W, lam):  # coefficients for penalty lam, by the smaller of the two systems; W = held-out rows
    m, s = X.mean(0), X.std(0); s = np.where(s > 0, s, 1); Z, V, mu = (X - m) / s, (W - m) / s, y.mean(); u, d, vt = np.linalg.svd(Z, full_matrices=False); a = u.T @ (y - mu); return np.stack([mu + (V @ vt.T) @ (d / (d ** 2 + q) * a) for q in lam])
def ridge_cv(D, seed):
    X, y = D["X"], D["y"]; lam = len(y) * np.logspace(-4, 4, 41); f = np.random.default_rng([seed, 5]).permutation(len(y)) % 5; e = sum(((ridge(X[f != k], y[f != k], X[f == k], lam) - y[f == k]) ** 2).sum(1) for k in range(5)); q = lam[[e.argmin()]]; return {k: ridge(X, y, D[k], q)[0] for k in ("Xt", "Xe")}
def bayes(D):
    M = D["meta"]; J = [t["inputs"][0] for t in M["terms"] if t["dense"]] + [t["inputs"][0] for t in M["large"] if t["kind"] == "lin"]; fit = lambda Z: np.column_stack([np.ones(len(Z))] + [F.value(t, Z) for t in M["large"]]); K = lambda Z: M["prior_sd"] ** 2 * Z[:, J] @ D["X"][:, J].T; V = K(D["X"]) + M["sd"] ** 2 * np.eye(M["N"])
    A = fit(D["X"]); g = np.linalg.solve(A.T @ np.linalg.solve(V, A), A.T @ np.linalg.solve(V, D["y"])); w = np.linalg.solve(V, D["y"] - A @ g); return {k: fit(D[k]) @ g + K(D[k]) @ w for k in ("Xt", "Xe")}
def least(D, Q): fit = lambda Z: np.column_stack([np.ones(len(Z))] + [F.value(t, Z) for t in Q]); b = np.linalg.lstsq(fit(D["X"]), D["y"], rcond=None)[0]; return {k: fit(D[k]) @ b for k in ("Xt", "Xe")}
if __name__ == "__main__":
    with open(sys.argv[3], "w") as f:
        for s in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
            D = F.draw(s); T = D["meta"]["terms"]; seen = [t for t in D["meta"].get("large", T) if t["seen"]]; P = dict(floor_detectable=least(D, seen), mean=least(D, [])) | (dict(floor_bayes=bayes(D), ridge=ridge_cv(D, s)) if NAME == "family_dense" else dict(floor_true=least(D, T)))
            for a, v in P.items(): f.write(json.dumps(dict(seed=s, arm=a + "_own", secs=0, status="ok", own={k: float(np.mean((v[Z] - D[g]) ** 2) / D[g].var()) for k, Z, g in (("mse_in", "Xt", "ft"), ("mse_ex", "Xe", "fe"))})) + "\n")
