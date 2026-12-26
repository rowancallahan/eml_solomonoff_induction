"""The background option on every fifth of the 560 open sets, beside today's stored answers (same settings as rules_run.py: 120 s, .92 for the fit, half per noise model if y > 0).   python background_run.py OPEN OUT k/n
Beside it: the average over linear equations (linear_only, 30 s), ridge and lasso.  Rows: equation for right terms, equation + background for the error."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, pickle, time, numpy as np, model as M, bench_unified as U, background as B; from scipy.special import logsumexp; from sklearn.linear_model import LassoCV; from indep_prior import coef
SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]; OPEN, OUT = sys.argv[1:3]; k, n = map(int, sys.argv[3].split("/")); Z = {int(q[:-2]): f for f in sorted(glob.glob(OPEN + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; P = dict(background=.5, g="hyper")
for s in SEEDS[k::n]:
    if os.path.exists(f"{OUT}/{s}.pkl"): continue
    z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; two = bool(y.min() > 0); T = .92 * 120; r = B.fit1(X, y, budget=T / 2 if two else T, prior=P, seed=0, max_gb=3); R = dict(normal={a: r[a] for a in ("logZ", "secs", "t", "t_search", "background", "mu", "share", "shares")} | dict(st=(r["st"].top, r["st"].trees, r["st"].v)))
    if two: q = U.fit1(X, y, "lognormal", budget=T - r["secs"], prior=dict(g="hyper"), seed=0, max_gb=3); R["lognormal"] = dict(logZ=q["logZ"], secs=q["secs"], st=(q["st"].top, q["st"].trees, q["st"].v))
    l = U.fit1(X, y, "normal", budget=30, linear_only=True, seed=0, max_gb=3); C = [q for q in l["m"].finite()]; w = np.array([q.lp for q in C]); w = np.exp(w - logsumexp(w)); b, a = np.zeros(X.shape[1]), 0.
    for q, u in zip(C, w):
        if u > 1e-6: a += u * q.v[0]; np.add.at(b, [e[1] for e in q.trees], u * q.v[1:])
    sd = X.std(0); ok = sd > 0; A = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]; h = np.zeros(X.shape[1]); h[ok] = coef("I", A, y - y.mean()) / sd[ok]; L = LassoCV(cv=5, alphas=60, max_iter=5000).fit(A, y); c = np.zeros(X.shape[1]); c[ok] = L.coef_ / sd[ok]
    R["linear"] = dict(average=(a, b), ridge=(y.mean() - X.mean(0) @ h, h), lasso=(y.mean() - X.mean(0) @ c, c), secs=l["secs"]); pickle.dump(R, open(f"{OUT}/{s}.tmp", "wb")); os.rename(f"{OUT}/{s}.tmp", f"{OUT}/{s}.pkl"); print(s, X.shape, {a: q for a, q in (("t", r["t"]), ("share", round(r["share"], 2)), ("secs", round(sum(R[q]["secs"] for q in R if q != "linear"))))}, flush=True)
