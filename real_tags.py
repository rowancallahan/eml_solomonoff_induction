"""Sparse / dense tags of the 47 real development sets, without our method. Rule, committed before it was run on any set:
Same five folds as the tables. RIDGE: RidgeCV on standardised inputs (real_cv.ridge). FEW: forward selection by residual sum of squares with least squares refits, at most K = min(10, floor(p / 2)) inputs (at least 1), their number (0..K) by 5-fold cross-validation inside the training rows.
d = mean over all held-out rows of (error^2 of FEW - error^2 of RIDGE) / mean of (y - training mean)^2; its posterior: Bayesian bootstrap over the held-out rows (audit/posterior.py, 100,000 draws).
dense: P(d > .01) >= .9.   sparse: P(d < .01) >= .9.   else unclear.   no linear signal (nls): both errors > .95, whatever d is.
wide: p >= N / 5, N the rows after the 1,500 cap, as in notes/real_sets_rule.md but on the capped N. The tag speaks of LINEAR structure only: a law like sin(x1) / x2 can be tagged anything.   usage: [MORE=1: the 64 added sets, results/real_tags_more.json] python real_tags.py -> results/real_tags.json and the table"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, numpy as np; from multiprocessing import Pool; sys.path.append("audit")
def path(X, y, K):  # forward selection -> chosen inputs in order
    R, r, S = X - X.mean(0), y - y.mean(), []; n0 = np.linalg.norm(R, axis=0)
    for _ in range(K):
        n = np.linalg.norm(R, axis=0); g = np.where(n > 1e-6 * n0, np.abs(R.T @ r) / np.where(n > 0, n, 1), 0.); g[S] = 0
        if g.max() <= 1e-10 * np.linalg.norm(y): break
        j = int(np.argmax(g)); S.append(j); q = R[:, j] / n[j]; R = R - np.outer(q, q @ R); r = r - q * (q @ r)
    return S
def ols(X, y, Z, S): A = np.linalg.lstsq(np.c_[np.ones(len(y)), X[:, S]], y, rcond=None)[0]; return np.c_[np.ones(len(Z)), Z[:, S]] @ A
def few(X, y, Z):
    K = max(1, min(10, X.shape[1] // 2)); g = np.random.default_rng(2).permutation(len(y)) % 5; E = np.zeros(K + 1)
    for k in range(5): t = g != k; S = path(X[t], y[t], K); E += [((ols(X[t], y[t], X[~t], S[:j]) - y[~t]) ** 2).sum() for j in range(K + 1)]
    k = int(np.argmin(E)); return ols(X, y, Z, path(X, y, K)[:k]), k
def tag(a):
    n, new = a; D = __import__("real_new" if new else "real_cv"); import posterior as P; A, B, C, k = [], [], [], []
    for f in range(5): X, y, Z, z = D.split(n, f"f{f}"); q, j = few(X, y, Z); r = __import__("real_cv").ridge(X, y, 0)["ridge"][0](Z); A += list((q - z) ** 2); B += list((r - z) ** 2); C += list((z - y.mean()) ** 2); k.append(j)
    A, B, c = np.array(A), np.array(B), np.mean(C); z = P.error((A - B) / c); N, p = len(A), D.data(n)[0].shape[1]; hi, lo = float((z > .01).mean()), float((z < .01).mean()); fe, re = A.mean() / c, B.mean() / c
    return dict(set=n, new=new, N=N, p=p, wide=p >= N / 5, few=float(fe), ridge=float(re), k=float(np.mean(k)), d=float(np.median(z)), lo=float(np.percentile(z, 10)), hi=float(np.percentile(z, 90)), p_dense=hi, tag="nls" if min(fe, re) > .95 else "dense" if hi >= .9 else "sparse" if lo >= .9 else "unclear")
if __name__ == "__main__":
    import real_new as N, real_cv as C; J = [(n, True) for n in N.Q.MORE] if N.MORE else [(n, True) for n in N.dev() + [e["name"] for e in N.S.EXTRA]] + [(n, False) for n in C.NAMES]
    import collections; from multiprocessing import get_context
    with get_context("spawn").Pool(2, maxtasksperchild=1) as P: R = P.map(tag, J, chunksize=1)  # one process per set: real_new and real_cv must not meet in one process
    json.dump(R, open("results/real_tags_more.json" if N.MORE else "results/real_tags.json", "w"), indent=0); print("| set | N | p | wide | few inputs (number) | ridge | few - ridge, median [80%] | P(> .01) | tag |\n|---|---|---|---|---|---|---|---|---|")
    for r in sorted(R, key=lambda r: (not r["wide"], r["tag"], r["set"])): print(f"| {r['set']} | {r['N']} | {r['p']} | {'wide' if r['wide'] else ''} | {r['few']:.3f} ({r['k']:.1f}) | {r['ridge']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_dense']:.2f} | {r['tag']} |")
    print(collections.Counter(("wide" if r["wide"] else "not wide", r["tag"]) for r in R))
