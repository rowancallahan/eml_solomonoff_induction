"""Is the g-prior the reason why strongly correlated inputs hurt us?  Simulated data only, plain inputs, linear output.   python indep_prior.py theory | sim SETS k/n OUT | report OUT..
Two priors on the coefficients of centred columns with standard deviation 1:   G: b ~ N(0, g s^2 (Z'Z)^-1), g = N (today)     I: b_k ~ N(0, s^2 tau) each on its own.   For uncorrelated columns I with tau = 1 IS G with g = N.
log evidence of I = -1/2 log|1 + tau Z'Z| - (N - 1)/2 log(y'(1 + tau Z Z')^-1 y / y'y).    tau: 1, or integrated over (1 + tau)^-1.5 / 2 (the hyper-g/n density with g = N tau)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, warnings, numpy as np, model as M; from math import log, lgamma; from scipy.special import logsumexp
TAU = np.exp(np.linspace(log(1e-3), log(1e6), 46)); PT = np.log(TAU) - log(2) - 1.5 * np.log1p(TAU); PT = PT - logsumexp(PT)
def ev(prior, Z, y):  # Z, y centred -> log evidence against no term
    N, K = Z.shape
    if not K: return 0.
    if prior == "G": r = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; return (N - 1 - K) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * (r @ r) / (y @ y))
    l, V = np.linalg.eigh(Z.T @ Z); l = np.maximum(l, 0); c = V.T @ (Z.T @ y); t = TAU if prior == "I" else np.ones(1); e = -np.log1p(t[:, None] * l).sum(1) / 2 - (N - 1) / 2 * np.log(np.maximum(1 - (t[:, None] * c ** 2 / (1 + t[:, None] * l)).sum(1) / (y @ y), 1e-15)); return logsumexp(e + PT) if prior == "I" else e[0]
def coef(prior, Z, y):  # posterior mean
    N, K = Z.shape
    if prior == "OLS" or not K: return np.linalg.lstsq(Z, y, rcond=None)[0]
    l, V = np.linalg.eigh(Z.T @ Z); l = np.maximum(l, 0); c = V.T @ (Z.T @ y); e = -np.log1p(TAU[:, None] * l).sum(1) / 2 - (N - 1) / 2 * np.log(np.maximum(1 - (TAU[:, None] * c ** 2 / (1 + TAU[:, None] * l)).sum(1) / (y @ y), 1e-15)) + PT; w = np.exp(e - logsumexp(e)); return V @ (w @ (TAU[:, None] * c / (1 + TAU[:, None] * l)))
def choose(prior, Z, y, most=40):  # steps (add, drop, swap for the best additions) on the exact score with the package's prices; also the scores of all equations met
    p = Z.shape[1]; bit = M.LN2 * (M.bits([("x", 0)], p, M.SHARE) + M.STD.root); lp = lambda S: ev(prior, Z[:, S], y) + lgamma(len(S) + 1) - bit * len(S); S, best, seen = [], 0., {(): 0.}
    while True:
        r = y - Z[:, S] @ coef("OLS" if prior == "G" else "I", Z[:, S], y); Q = np.linalg.qr(Z[:, S])[0] if S else np.zeros((len(y), 0)); P = Z - Q @ (Q.T @ Z); d = (P * P).sum(0); g = (P.T @ y) ** 2 / np.where(d > 1e-8 * len(y), d, np.inf); near = [j for j in dict.fromkeys([*np.argsort(-g)[:15], *np.argsort(-np.abs(Z.T @ r))[:15]]) if j not in S]
        C = [sorted(S + [j]) for j in near if len(S) < most] + [[i for i in S if i != k] for k in S] + [sorted([i for i in S if i != k] + [j]) for k in S for j in near[:8]]; C = [c for c in C if tuple(c) not in seen]
        for c in C: seen[tuple(c)] = lp(c)
        b = max(C, key=lambda c: seen[tuple(c)], default=None)
        if b is None or seen[tuple(b)] <= best + 1e-9: return S, seen
        S, best = b, seen[tuple(b)]
def background(A, y, grid=(0., 1e-4, 3e-4, 1e-3, 3e-3, .01, .03, .1, .3)):  # y = equation + sum over ALL inputs of small effects u_j ~ N(0, s^2 t) + noise: closed form, the noise covariance is 1 + t Z Z'.  Whitened data, today's search and prior G; t by the evidence
    l, U = np.linalg.eigh(A @ A.T); l = np.maximum(l, 0); best = None
    for t in grid:
        W = (U / np.sqrt(1 + t * l)) @ U.T; Aw, yw = W @ A, W @ y; S, seen = choose("G", Aw, yw); e = seen[tuple(S)] - np.log1p(t * l).sum() / 2 - (len(y) - 1) / 2 * log((yw @ yw) / (y @ y))
        if best is None or e > best[0]: b = np.zeros(A.shape[1]); b[S] = coef("OLS", Aw[:, S], yw); u = t * A.T @ (W @ (W @ (y - A @ b))); best = e, t, S, b, u
    return best[1:]
def data(kind, rng, N, n):  # inputs, noiseless signal for N + n rows
    T = N + n
    if kind[:7] == "spectra": p = 235; w = np.linspace(0, 1, p); F = np.array([np.exp(-(w - c) ** 2 / 2 / s ** 2) for c, s in zip(rng.random(12), rng.uniform(.05, .25, 12))]); L = rng.standard_normal((T, 12)) * rng.lognormal(0, 1, 12); X = L @ F + .002 * rng.standard_normal((T, p)); f = L[:, :3] @ rng.standard_normal(3) if kind == "spectra, 3 substances" else X[:, rng.choice(p, 3, replace=False)] @ rng.standard_normal(3)
    else:
        rho = float(kind.split()[-1]); p = 200; X = np.sqrt(rho) * rng.standard_normal((T, 1)) + np.sqrt(1 - rho) * rng.standard_normal((T, p)); X = X * rng.choice([-1, 1], p); b = np.zeros(p); k = p if kind[:5] == "dense" else 5; b[rng.choice(p, k, replace=False)] = rng.standard_normal(k); f = X @ b; global TRUE; TRUE = b
    return X, f
KINDS = ("spectra, 3 substances", "spectra, 3 inputs", "dense 0.0", "dense 0.5", "dense 0.9", "sparse 0.0", "sparse 0.5", "sparse 0.9")
if __name__ == "__main__" and sys.argv[1] == "theory":
    rng = np.random.default_rng(0); N = 200; print("two columns, correlation r, y = x1 - x2 seen with noise sd .5 of the signal:\n| r | size of the coefficients | log evidence G | I | spread cost G | spread cost I | coefficient: OLS, G, I |\n|---|---|---|---|---|---|---|")
    for r in (0., .9, .99, .999, .9999):
        u, v = np.linalg.qr(np.c_[np.ones(N), rng.standard_normal((N, 3))])[0][:, 1:3].T * np.sqrt(N); Z = np.c_[u, r * u + np.sqrt(1 - r * r) * v]; f = Z[:, 0] - Z[:, 1]; f = f / f.std(); y = f + .5 * rng.standard_normal(N); y = y - y.mean(); l = np.linalg.eigvalsh(Z.T @ Z); print(f"| {r} | {1 / np.sqrt(2 - 2 * r):.1f} | {ev('G', Z, y):.1f} | {ev('I', Z, y):.1f} | {np.log1p(N):.1f} | {np.log1p(l).sum() / 2:.1f} | {coef('OLS', Z, y)[0]:.2f}, {coef('OLS', Z, y)[0] * N / (N + 1):.2f}, {coef('I', Z, y)[0]:.2f} |")
elif __name__ == "__main__" and sys.argv[1] == "sim":
    from sklearn.linear_model import LassoCV; warnings.filterwarnings("ignore"); k, n = map(int, sys.argv[3].split("/")); o = open(f"{sys.argv[4]}_{k}.jsonl", "w")
    for s, kind, noise in [(s, a, q) for s in range(int(sys.argv[2])) for a in KINDS for q in (.1, .5)][k::n]:
        rng = np.random.default_rng([7_500_000 + s, KINDS.index(kind), int(noise * 10)]); N = 130; X, f = data(kind, rng, N, 2000); f = f / f[:N].std(); y = f[:N] + noise * rng.standard_normal(N); mu, sd = X[:N].mean(0), X[:N].std(0); Z = (X - mu) / sd; A, B = Z[:N], Z[N:]; yc = y - y.mean(); t = f[N:]; v = t.var(); E = {}; err = lambda S, b: float(np.mean((B[:, S] @ b + y.mean() - t) ** 2) / v)
        for P in ("G", "I"):
            S, seen = choose(P, A, yc); E[f"eq {P}, OLS"] = err(S, coef("OLS", A[:, S], yc)); E[f"eq {P}, I"] = err(S, coef("I", A[:, S], yc)); E["terms " + P] = len(S); E["size " + P] = float(np.abs(coef("OLS", A[:, S], yc)).max()) if S else 0.; top = sorted(seen.items(), key=lambda q: -q[1])[:200]; w = np.exp(np.array([q[1] for q in top]) - top[0][1]); w /= w.sum(); b = np.zeros(A.shape[1])
            for a, (q, _) in zip(w, top): b[list(q)] += a * coef("OLS" if P == "G" else "I", A[:, list(q)], yc)
            E[f"averaged {P}"] = err(slice(None), b)
        t0, S0, b0, u0 = background(A, yc); E["eq + background"] = err(slice(None), b0 + u0); E["terms B"] = len(S0); E["t"] = t0; E["background only"] = int(t0 > 0 and not S0)
        if kind[:6] == "sparse": S1 = sorted(np.flatnonzero(TRUE)); bit = M.LN2 * (M.bits([("x", 0)], A.shape[1], M.SHARE) + M.STD.root); E["truth - found"] = ev("G", A[:, S1], yc) + lgamma(len(S1) + 1) - bit * len(S1) - max(choose("G", A, yc)[1].values())
        E["ridge, all"] = err(slice(None), coef("I", A, yc)); L = LassoCV(cv=5, alphas=60, max_iter=5000).fit(A, y); E["lasso"] = float(np.mean((L.predict(B) - t) ** 2) / v); E["terms lasso"] = int((L.coef_ != 0).sum()); S = np.flatnonzero(L.coef_); E["lasso's terms, OLS"] = err(S, coef("OLS", A[:, S], yc)) if len(S) < N - 5 else 1.; print(json.dumps(dict(kind=kind, noise=noise, seed=s, **E)), file=o, flush=True)
elif __name__ == "__main__":
    Q = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; C = ["eq G, OLS", "eq G, I", "eq I, OLS", "eq I, I", "averaged G", "averaged I", "eq + background", "ridge, all", "lasso", "lasso's terms, OLS"]; print("| inputs | noise | sets | " + " | ".join(C) + " | terms G / I / background / lasso | largest coefficient G / I |\n|" + "---|" * (len(C) + 5))
    for k in KINDS:
        for z in (.1, .5):
            V = [q for q in Q if q["kind"] == k and q["noise"] == z]
            if V: print(f"| {k} | {z} | {len(V)} | " + " | ".join(f"{np.mean([min(1, q[c]) for q in V]):.4f}" for c in C) + f" | {np.median([q['terms G'] for q in V]):.0f} / {np.median([q['terms I'] for q in V]):.0f} / {np.median([q['terms B'] for q in V]):.0f} / {np.median([q['terms lasso'] for q in V]):.0f} | {np.median([q['size G'] for q in V]):.1f} / {np.median([q['size I'] for q in V]):.1f} |")
    V = [q for q in Q if "truth - found" in q]; print("sparse sets, score of the true equation above the one found, nats:", {k: [round(q["truth - found"], 1) for q in V if q["kind"] == k and q["truth - found"] > .01] for k in KINDS if k[:6] == "sparse"}, "of", len(V))
