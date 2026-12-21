"""Sparse linear regression as a special case of the graph model: K linear roots x_j (depth-0 EML graph, e - (c + sum w x) after the
exp/log link) under the collapsed g-prior output layer. Evidence = Graph.lev (reused). Support prior: beta-binomial over the p inputs: bb = BB(1,1), bbp = BB(1,p) (sparser, Castillo-van der Vaart style), poisson = K~Poisson(1) (graph default).
Sampler: locally informed (Zanella, Barker balancing g(t)=t/(1+t)) add / delete / swap MH over supports using sufficient statistics G = XcᵀXc, xy = Xcᵀyc.
Usage: python linreg_mcmc.py   (writes results/linreg_ours_v1.jsonl, figures/linreg_v1.png)"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json, time, sys
import numpy as np
from math import lgamma, log
from scipy.special import logsumexp, gammaln
from multiprocessing import Pool
import bench_linreg as B
from graph_eml import Graph

class Lin(Graph):  # graph model restricted to K roots on leaves x_j; only lev() is inherited, state is the support S
    def __init__(s, X, y, prior="bb", a=1., b=1., seed=0):
        s.N, s.p = X.shape; s.fam = "gaussian"; s.rng = np.random.default_rng(seed); s.prior, s.a, s.b = prior, a, b * s.p if prior == "bbp" else b
        Xc, yc = X - X.mean(0), y - y.mean(); s.yy = yc @ yc
        s.c0 = lgamma((s.N - 1) / 2) - (s.N - 1) / 2 * np.log(np.pi * s.yy) - np.log(s.N) / 2
        s.G, s.xy, s.gd = Xc.T @ Xc, Xc.T @ yc, (Xc ** 2).sum(0)
    def lpS(s, K):  # log prior of one specific support of size K
        if s.prior in ("bb", "bbp"): return gammaln(K + s.a) + gammaln(s.p - K + s.b) - gammaln(s.p + s.a + s.b) - (gammaln(s.a) + gammaln(s.b) - gammaln(s.a + s.b))
        return -1 - gammaln(K + 1) - (gammaln(s.p + 1) - gammaln(K + 1) - gammaln(s.p - K + 1))  # per-root: K ~ Poisson(1), uniform set given K
    def post(s, R, K): return s.lev(R, K) + s.lpS(K)
    def fit(s, S):
        A = s.G[np.ix_(S, S)]; Ai = np.linalg.inv(A); b = Ai @ s.xy[S]; return A, Ai, b, s.xy[S] @ b
    def nbr(s, S):  # log posterior of every add (p), delete (k), swap (k, p) neighbour of support S, all from one inverse
        k = len(S); A, Ai, b, R = s.fit(S); GS = s.G[:, S]; U = GS @ Ai; c = s.xy - GS @ b; d = s.gd - (U * GS).sum(1)
        ins = np.zeros(s.p, bool); ins[S] = True; d = np.where(ins | (d < 1e-8 * s.gd), np.nan, d)
        add = s.post(R + c ** 2 / d, k + 1)
        dele = s.post(R - b ** 2 / np.diag(Ai), k - 1) if k > 1 else np.full(k, -np.inf)
        sw = s.post(R + (c ** 2 / d)[:, None] - (b[None] - U * (c / d)[:, None]) ** 2 / (np.diag(Ai)[None] + U ** 2 / d[:, None]), k)  # (p, k)
        add, sw = np.nan_to_num(add, nan=-np.inf), np.nan_to_num(sw, nan=-np.inf)
        return np.r_[add, dele, sw.T.ravel()], s.post(R, k)
    def move(s, S, i):  # decode neighbour index i
        k = len(S)
        if i < s.p: return np.r_[S, i]
        if i < s.p + k: return np.delete(S, i - s.p)
        r, j = divmod(i - s.p - k, s.p); T = S.copy(); T[r] = j; return T
    def run(s, T, S0=None):
        S = np.array([int(np.argmax(s.xy ** 2 / s.gd))]) if S0 is None else S0; nb, lp = s.nbr(S); Ss, lps = [], []
        for t in range(T):
            lw = -np.logaddexp(0, lp - nb); W = logsumexp(lw); i = s.rng.choice(len(nb), p=np.exp(lw - W)); S2 = s.move(S, i)
            nb2, lp2 = s.nbr(S2)
            assert abs((nb[i] - lp2)) < 1e-6 * max(1, abs(lp2)), (nb[i], lp2)  # neighbour table matches a direct refit
            if np.log(s.rng.random()) < W - logsumexp(-np.logaddexp(0, lp2 - nb2)): S, nb, lp = S2, nb2, lp2
            Ss.append(np.sort(S)); lps.append(lp)
        return Ss, np.array(lps)

def one(args):
    p, seed, prior, T = args; X, y, Xt, yt, beta = B.sim(p, seed); N = len(y); k = int((beta != 0).sum()); out = dict(p=p, seed=seed, prior=prior, k=k, T=T)
    t0 = time.time(); m = Lin(X, y, prior, seed=seed); Ss, lps = m.run(T); out["wall"] = time.time() - t0
    h = lps[T // 2:]; out["conv_iter"] = int(np.argmax(lps >= np.median(h) - 2)); pip = np.zeros(p)
    for S in Ss[T // 2:]: pip[S] += 1 / (T - T // 2)
    S = np.flatnonzero(pip > .5); A, Ai, bh, R = m.fit(S); Xc, yc = X - X.mean(0), y - y.mean(); ols = np.linalg.lstsq(Xc[:, S], yc, rcond=None)[0]
    post = N / (N + 1) * ols; assert np.allclose(post, N / (N + 1) * bh) and np.allclose(post, ols, rtol=2e-3, atol=1e-6), "posterior mean != OLS on support"
    s2 = ((yc - Xc[:, S] @ ols) ** 2).sum() / (N - len(S) - 1); sd = np.sqrt(s2 * np.diag(Ai) * N / (N + 1)); bhat = np.zeros(p); bhat[S] = post
    sc = B.score(beta, bhat); T_ = np.flatnonzero(beta)
    z = np.abs(bhat[T_] - beta[T_]) / sd[np.searchsorted(S, T_)] if sc["missed"] == 0 else np.full(k, np.inf)
    out.update(sc, zmax=float(z.max()), pip_min_true=float(pip[T_].min()), pip_max_false=float(np.delete(pip, T_).max()),
               exact=sc["tp"] == k and sc["fp"] == 0, recovered=bool(sc["tp"] == k and sc["fp"] == 0 and z.max() <= 3), mean_K=float(np.mean([len(x) for x in Ss[T // 2:]])),
               logpost_final=float(lps[-1]), trace=lps[::max(1, T // 100)].tolist())
    if prior == "bb":  # references on the same data
        from sklearn.linear_model import LassoCV
        t0 = time.time(); ls = LassoCV(cv=5, n_jobs=1).fit(X, y); lb = ls.coef_; out["lasso"] = dict(B.score(beta, lb), wall=time.time() - t0)
        Xo = np.c_[np.ones(N), X[:, T_]]; co = np.linalg.lstsq(Xo, y, rcond=None)[0]; r = y - Xo @ co; Ao = np.linalg.inv(Xo.T @ Xo); so = np.sqrt(r @ r / (N - k - 1) * np.diag(Ao))[1:]
        bo = np.zeros(p); bo[T_] = co[1:]; zo = np.abs(co[1:] - beta[T_]) / so; out["oracle"] = dict(B.score(beta, bo), zmax=float(zo.max()), recovered=bool(zo.max() <= 3))
        out["bits_true_support"] = float(-m.lpS(k) / log(2)); out["bits_poisson"] = float(-Lin(X, y, "poisson").lpS(k) / log(2))
    return out

if __name__ == "__main__":
    P_, seeds = (100, 500, 1000), range(5); T = dict(zip(P_, (200, 600, 1200)))
    jobs = [(p, s, pr, T[p]) for p in P_ for s in seeds for pr in ("bb", "bbp", "poisson")]
    with Pool(4) as pool: res = pool.map(one, jobs, chunksize=1)
    with open("results/linreg_ours_v1.jsonl", "w") as f:
        for r in res: f.write(json.dumps(r) + "\n")
    for r in res: print({k: v for k, v in r.items() if k != "trace"})
