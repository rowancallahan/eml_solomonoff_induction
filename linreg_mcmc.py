"""Specialized baseline for the linear suite (bench_unified.py linreg): the earlier support-only sampler, kept standalone.
K linear roots x_j under the collapsed g-prior (g = N), BB(1, p) inclusion prior, locally informed (Barker) add / delete / swap from the
sufficient statistics G = Xc'Xc, xy = Xc'yc. graph_eml.py v2 contains this as the special case 'all roots are leaves' (same evidence, same moves
via its pool); this file is only the reference it is compared with, plus LassoCV and the oracle OLS. It cannot represent interactions."""
import time, numpy as np
from math import lgamma
from scipy.special import logsumexp, gammaln

class Lin:
    def __init__(s, X, y, seed=0):
        s.N, s.p = X.shape; s.rng = np.random.default_rng(seed); Xc, yc = X - X.mean(0), y - y.mean(); s.yy = yc @ yc
        s.c0 = lgamma((s.N - 1) / 2) - (s.N - 1) / 2 * np.log(np.pi * s.yy) - np.log(s.N) / 2; s.G, s.xy, s.gd = Xc.T @ Xc, Xc.T @ yc, (Xc ** 2).sum(0)
    def post(s, R, K):  # g-prior log evidence + log BB(1, p) prior of one support of size K
        lev = s.c0 + (s.N - 1 - K) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * np.maximum(1 - R / s.yy, 1e-15))
        return lev + gammaln(K + 1) + gammaln(2 * s.p - K) - gammaln(2 * s.p + 1) + np.log(s.p)
    def nbr(s, S):  # log posterior of every add (p), delete (k), swap (k, p) neighbour of support S, all from one inverse
        k = len(S); A = s.G[np.ix_(S, S)]; Ai = np.linalg.inv(A); b = Ai @ s.xy[S]; R = s.xy[S] @ b; GS = s.G[:, S]; U = GS @ Ai; c = s.xy - GS @ b; d = s.gd - (U * GS).sum(1)
        ins = np.zeros(s.p, bool); ins[S] = True; d = np.where(ins | (d < 1e-8 * s.gd), np.nan, d)
        add = s.post(R + c ** 2 / d, k + 1); dele = s.post(R - b ** 2 / np.diag(Ai), k - 1) if k > 1 else np.full(k, -np.inf)
        sw = s.post(R + (c ** 2 / d)[:, None] - (b[None] - U * (c / d)[:, None]) ** 2 / (np.diag(Ai)[None] + U ** 2 / d[:, None]), k)
        return np.r_[np.nan_to_num(add, nan=-np.inf), dele, np.nan_to_num(sw, nan=-np.inf).T.ravel()], s.post(R, k)
    def move(s, S, i):
        k = len(S)
        if i < s.p: return np.r_[S, i]
        if i < s.p + k: return np.delete(S, i - s.p)
        r, j = divmod(i - s.p - k, s.p); T = S.copy(); T[r] = j; return T
    def run(s, T):
        S = np.array([int(np.argmax(s.xy ** 2 / s.gd))]); nb, lp = s.nbr(S); Ss = []
        for t in range(T):
            lw = -np.logaddexp(0, lp - nb); W = logsumexp(lw); i = s.rng.choice(len(nb), p=np.exp(lw - W)); S2 = s.move(S, i); nb2, lp2 = s.nbr(S2)
            assert abs(nb[i] - lp2) < 1e-6 * max(1, abs(lp2)), (nb[i], lp2)  # neighbour table matches a direct refit
            if np.log(s.rng.random()) < W - logsumexp(-np.logaddexp(0, lp2 - nb2)): S, nb, lp = S2, nb2, lp2
            Ss.append(np.sort(S))
        return Ss

def baselines(X, y, Xt, yt, beta, seed):
    """Support recovery (exact = true support, nothing else), test R^2 and wall time of: the specialized sampler (posterior inclusion > 1/2), LassoCV, oracle OLS."""
    from sklearn.linear_model import LassoCV
    N, p = X.shape; T_ = np.flatnonzero(beta); out = {}
    def ols(S): D = np.c_[np.ones(N), X[:, S]]; c = np.linalg.lstsq(D, y, rcond=None)[0]; return float(1 - np.mean((np.c_[np.ones(len(Xt)), Xt[:, S]] @ c - yt) ** 2) / np.var(yt))
    t = time.time(); T = max(200, int(1.2 * p)); Ss = Lin(X, y, seed).run(T); pip = np.zeros(p)
    for S in Ss[T // 2:]: pip[S] += 1 / (T - T // 2)
    S = np.flatnonzero(pip > .5); out["specialized"] = dict(exact=bool(set(S) == set(T_)), fp=len(set(S) - set(T_)), missed=len(set(T_) - set(S)), test_r2=ols(S), secs=round(time.time() - t, 1))
    t = time.time(); ls = LassoCV(cv=5, n_jobs=1).fit(X, y); S = np.flatnonzero(ls.coef_)
    out["lasso"] = dict(exact=bool(set(S) == set(T_)), fp=len(set(S) - set(T_)), missed=len(set(T_) - set(S)), test_r2=float(1 - np.mean((ls.predict(Xt) - yt) ** 2) / np.var(yt)), secs=round(time.time() - t, 1))
    out["oracle"] = dict(test_r2=ols(T_)); return out
