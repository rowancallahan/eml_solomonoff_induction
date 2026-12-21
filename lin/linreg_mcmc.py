"""Sparse regression inside the graph model: roots are leaves x_j or mul nodes x_a*x_b (a depth-1 EML-graph node, mul macro), a and b collapsed
under the g-prior (g = N) with Graph.lev as evidence. State = support S over a lazily grown pool of root columns (p leaves + mul nodes).
Moves: locally informed (Zanella, Barker balancing) add / delete / leaf-swap MH, all neighbours scored at once from sufficient statistics
(pool Gram G, xy). A mul node (a, b) can be added only if both a and b are present in S (as leaves or parents of nodes), a symmetric rule.
Prior per type: beta-binomial BB(1, universe) on leaves (universe p) and on nodes (universe p(p-1)/2). Support size is capped at N-2 (asserted).
Usage: python linreg_mcmc.py [regime ...]   -> results/linreg_ours.jsonl (appended per regime), figures/linreg.png"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json, time, sys, itertools
import numpy as np
from math import lgamma
from scipy.special import logsumexp, gammaln
from multiprocessing import Pool
import bench_linreg as B
from graph_eml import Graph
lbb = lambda K, U, a=1.: gammaln(K + a) + gammaln(U - K + U) - gammaln(U + a + U) - (gammaln(a) + gammaln(U) - gammaln(a + U))  # BB(a, b=U), one set of size K

class Lin(Graph):  # only lev() is inherited: the graph model's collapsed g-prior evidence. Root id: leaf j < p, mul node (a<b) = p + a*p + b
    def __init__(s, X, y, seed=0, comp=None):
        s.N, s.p = X.shape; s.comp = s.N < s.p if comp is None else comp; s.fam = "gaussian"; s.rng = np.random.default_rng(seed); s.X = X; s.P2 = s.p * (s.p - 1) / 2; p = s.p
        s.yc = y - y.mean(); s.yy = s.yc @ s.yc; s.c0 = lgamma((s.N - 1) / 2) - (s.N - 1) / 2 * np.log(np.pi * s.yy) - np.log(s.N) / 2
        s.Xc = X - X.mean(0); s.G = s.Xc.T @ s.Xc; s.xy = s.Xc.T @ s.yc
    def post(s, R, K, nn): return np.where(K <= s.N - 2, s.lev(R, K), -np.inf), lbb(K - nn, s.p) + lbb(nn, s.P2)  # (log evidence, log prior); nn = number of node roots
    def keys(s, ids): return [divmod(int(i) - s.p, s.p) for i in ids]
    def cols(s, ids):  # centred root columns (N, len(ids)) for leaf / node ids
        ids = np.asarray(ids); Z = np.empty((s.N, len(ids))); lf = ids < s.p; Z[:, lf] = s.Xc[:, ids[lf]]
        if (~lf).any(): ab = np.array(s.keys(ids[~lf])); z = s.X[:, ab[:, 0]] * s.X[:, ab[:, 1]]; Z[:, ~lf] = z - z.mean(0)
        return Z
    def present(s, S): return sorted({int(i) for i in S if i < s.p} | {v for ab in s.keys([i for i in S if i >= s.p]) for v in ab})
    def design(s, S, X):  # test-time columns centred with training means
        ab = s.keys([i for i in S if i >= s.p]); mu = {i: (s.X[:, i].mean() if i < s.p else (s.X[:, divmod(i - s.p, s.p)[0]] * s.X[:, divmod(i - s.p, s.p)[1]]).mean()) for i in S}
        return np.stack([(X[:, i] if i < s.p else X[:, divmod(i - s.p, s.p)[0]] * X[:, divmod(i - s.p, s.p)[1]]) - mu[i] for i in S], 1)
    def fit(s, S): Z = s.cols(S); A = Z.T @ Z; Ai = np.linalg.inv(A); b = Ai @ (Z.T @ s.yc); return Ai, b, (Z.T @ s.yc) @ b
    def nbr(s, S):  # log posterior of every add (leaves + mul nodes over present inputs), delete, leaf swap; O(p k^2 + N Q k), Q = #pairs
        S = np.asarray(S); k, p = len(S), s.p; dn = S >= p; nn = int(dn.sum()); pr = s.present(S); Z = s.cols(S); A = Z.T @ Z; Ai = np.linalg.inv(A); xS = Z.T @ s.yc; b = Ai @ xS; R = xS @ b
        ab = np.array(list(itertools.combinations(pr, 2)), int).reshape(-1, 2); cand = np.r_[np.arange(p), p + ab[:, 0] * p + ab[:, 1]]; zn = s.X[:, ab[:, 0]] * s.X[:, ab[:, 1]]; Zn = zn - zn.mean(0)
        Gl = np.empty((p, k)); Gl[:, ~dn] = s.G[:, S[~dn]]; Gl[:, dn] = s.Xc.T @ Z[:, dn]
        GS = np.r_[Gl, Zn.T @ Z]; xyc = np.r_[s.xy, Zn.T @ s.yc]; gd = np.r_[np.diag(s.G), (Zn ** 2).sum(0)]; isn = cand >= p
        U = GS @ Ai; c = xyc - GS @ b; d = gd - (U * GS).sum(1); d = np.where(np.isin(cand, S) | (d < 1e-8 * gd), np.nan, d)
        add, addp = s.post(R + c ** 2 / d, k + 1, nn + isn); legal = np.ones(k, bool)
        for t in np.flatnonzero(dn): legal[t] = set(s.keys([S[t]])[0]) <= set(s.present(np.delete(S, t)))  # the reverse add must be legal
        dl, dp_ = s.post(R - b ** 2 / np.diag(Ai), k - 1, nn - dn); dele = np.where(legal & (k > 1), dl, -np.inf)
        cp, dp, Up = c[:p], d[:p], U[:p]; sw, swp = s.post(R + (cp ** 2 / dp)[:, None] - (b[None] - Up * (cp / dp)[:, None]) ** 2 / (np.diag(Ai)[None] + Up ** 2 / dp[:, None]), k, nn); sw[:, dn] = -np.inf
        L0, P0 = s.post(R, k, nn); nz = lambda v: np.nan_to_num(v, nan=-np.inf)
        Lt, Pt = [nz(add), dele, nz(sw).T.ravel()], [addp, dp_ * np.ones(k), np.broadcast_to(swp, (k, p)).ravel() if np.ndim(swp) else np.full(k * p, swp)]; ab2, cdl = np.zeros((0, 3), int), []
        if s.comp:  # compound grow: add mul node (a present, b absent) together with the missing leaf b; reverse: delete a node and its sole-use parent leaf
            oth = np.setdiff1d(np.arange(p), pr); A_, B_ = np.meshgrid(pr, oth, indexing="ij"); A_, B_ = A_.ravel(), B_.ravel(); lo, hi = np.minimum(A_, B_), np.maximum(A_, B_)
            z2 = s.X[:, lo] * s.X[:, hi]; Z2 = z2 - z2.mean(0); G2 = Z2.T @ Z; xy2 = Z2.T @ s.yc; gd2 = (Z2 ** 2).sum(0); U2 = G2 @ Ai; c2 = xy2 - G2 @ b; d2 = gd2 - (U2 * G2).sum(1)
            Gv = Gl[B_]; Uv = Gv @ Ai; cv = s.xy[B_] - Gv @ b; dv = np.diag(s.G)[B_] - (Uv * Gv).sum(1); e = (Z2 * s.Xc[:, B_]).sum(0) - (U2 * Gv).sum(1); det = d2 * dv - e ** 2
            q = (c2 ** 2 * dv - 2 * c2 * cv * e + cv ** 2 * d2) / np.where(det > 0, det, np.nan); q = np.where((d2 > 1e-8 * gd2) & (dv > 1e-8 * np.diag(s.G)[B_]) & (det > 1e-8 * d2 * dv), q, np.nan)
            l2, p2 = s.post(R + q, k + 2, nn + 1); Lt.append(nz(l2)); Pt.append(p2 * np.ones(len(q))); ab2 = np.c_[p + lo * p + hi, B_, np.zeros(len(B_), int)]
            for t in np.flatnonzero(dn):
                for bb in s.keys([S[t]])[0]:
                    l = np.flatnonzero(S == bb); a = (set(s.keys([S[t]])[0]) - {bb}).pop()
                    if len(l) and k > 2:
                        rest = np.delete(S, [t, l[0]]); pres = set(s.present(rest))
                        if a in pres and bb not in pres: cdl.append((t, l[0]))
            ld, pd_ = [], []
            for t, l in cdl: ix = [t, l]; ld.append(R - b[ix] @ np.linalg.solve(Ai[np.ix_(ix, ix)], b[ix])); 
            if cdl: l3, p3 = s.post(np.array(ld), k - 2, nn - 1); Lt.append(nz(l3)); Pt.append(p3 * np.ones(len(cdl)))
        return np.concatenate(Lt), np.concatenate(Pt), (float(L0), float(P0)), (cand, ab2, cdl)
    def move(s, S, i, aux):
        cand, ab2, cdl = aux; k = len(S); n1 = len(cand)
        if i < n1: return np.r_[S, cand[i]]
        if i < n1 + k: return np.delete(S, i - n1)
        i -= n1 + k
        if i < k * s.p: r, j = divmod(i, s.p); T = S.copy(); T[r] = j; return T
        i -= k * s.p
        if i < len(ab2): return np.r_[S, ab2[i, 0], ab2[i, 1]]
        return np.delete(S, list(cdl[i - len(ab2)]))
    def run(s, T):  # informed MH chain from the best single root; state (S, Ltab, Ptab, (L0, P0), aux)
        S = np.array([int(np.argmax(s.xy ** 2 / np.diag(s.G)))]); Lt, Pt, lp, aux = s.nbr(S); Ss, lps = [], []
        for t in range(T):
            nb, c = Lt + Pt, sum(lp); lw = -np.logaddexp(0, c - nb); W = logsumexp(lw); i = s.rng.choice(len(nb), p=np.exp(lw - W)); S2 = s.move(S, i, aux)
            L2, P2, lp2, aux2 = s.nbr(S2); assert abs(Lt[i] - lp2[0]) < 1e-6 * max(1, abs(lp2[0])) and abs(Pt[i] - lp2[1]) < 1e-6 * max(1, abs(lp2[1])), "neighbour table != direct refit"
            assert len(S2) <= s.N - 2 and len(set(S2)) == len(S2)
            if np.log(s.rng.random()) < W - logsumexp(-np.logaddexp(0, sum(lp2) - (L2 + P2))): S, Lt, Pt, lp, aux = S2, L2, P2, lp2, aux2
            Ss.append(np.sort(S)); lps.append(sum(lp))
        return Ss, np.array(lps)

def ols_sd(Z, yc, N):  # shrunk posterior mean (g = N) and sd of the OLS coefficients
    ols = np.linalg.lstsq(Z, yc, rcond=None)[0]; K = Z.shape[1]; s2 = ((yc - Z @ ols) ** 2).sum() / (N - K - 1)
    return ols * N / (N + 1), ols, np.sqrt(s2 * np.diag(np.linalg.inv(Z.T @ Z)) * N / (N + 1))

CUSTOM = {f"p{p}_{t}": dict(p=p, **kw) for p in (100, 500) for t, kw in (("rho0.5", dict(rho=.5)), ("rho0.9", dict(rho=.9)), ("snr2", dict(snr=2.)))}
def simc(p, seed, rho=0., snr=10., N=2000):  # local correlated-design / low-SNR simulator: AR(1) columns, same coefficient scheme as bench_linreg.sim
    rng = np.random.default_rng(seed); k = round(.05 * p); beta = np.zeros(p); S = rng.choice(p, k, replace=False); beta[S] = rng.uniform(.5, 2, k) * rng.choice([-1, 1], k)
    def ar(n):
        Z = rng.standard_normal((n, p)); 
        for j in range(1, p): Z[:, j] = rho * Z[:, j - 1] + np.sqrt(1 - rho ** 2) * Z[:, j]
        return Z
    X, Xt = ar(N), ar(N); f, ft = 1 + X @ beta, 1 + Xt @ beta; sd = f.std() / snr
    return X, f + sd * rng.standard_normal(N), Xt, ft + sd * rng.standard_normal(N), beta, None

def one(args):
    reg, seed, T = args; X, y, Xt, yt, beta, gam = simc(seed=seed, **CUSTOM[reg]) if reg in CUSTOM else B.sim(seed=seed, **B.REGIMES[reg]); N, p = X.shape; k = int((beta != 0).sum()); T_ = np.flatnonzero(beta)
    out = dict(regime=reg, p=p, N=N, seed=seed, k=k, inter=gam is not None, T=T); yc = y - y.mean(); r2 = lambda yh: float(1 - ((yt - yh) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    t0 = time.time(); m = Lin(X, y, seed=seed); Ss, lps = m.run(T); out["wall"] = time.time() - t0; h = T // 2
    out["conv_iter"] = int(np.argmax(lps >= np.median(lps[h:]) - 2)); pip = {}
    for S in Ss[h:]:
        for i in S: pip[int(i)] = pip.get(int(i), 0) + 1 / (T - h)
    S = Ss[h + int(np.argmax(lps[h:]))]; Z = m.design(S, X); post, ols, sd = ols_sd(Z, yc, N)
    assert np.allclose(post, ols * N / (N + 1)) and np.allclose(m.fit(S)[1] * N / (N + 1), post) and np.allclose(post, ols, rtol=2e-3 + 1 / N), "posterior mean != OLS on support"
    assert max(len(x) for x in Ss) <= N - 2
    leaf = S < p; bh = np.zeros(p); bh[S[leaf]] = post[leaf]; nodes = [(m.keys([i])[0], post[j], sd[j]) for j, i in enumerate(S) if i >= p]
    gh = max(nodes, key=lambda v: abs(v[1])) if nodes else None; sc = B.score(beta, bh, gam, None if gh is None else (*gh[0], gh[1]))
    true_nodes = {tuple(sorted(gam[:2]))} if gam else set(); fpn = len([n for n in nodes if n[0] not in true_nodes])
    zs = [abs(post[list(S).index(j)] - beta[j]) / sd[list(S).index(j)] if j in S else np.inf for j in T_]
    nd = {n[0]: n for n in nodes}; tk = tuple(sorted(gam[:2])) if gam else None
    if gam: zs.append(abs(nd[tk][1] - gam[2]) / nd[tk][2] if tk in nd else np.inf)
    out.update(sc, fp_nodes=fpn, zmax=float(max(zs)), exact=bool(sc["tp"] == k and sc["fp"] == 0 and fpn == 0 and (not gam or sc["interaction"])),
               pip_min_true=float(min(pip.get(int(j), 0) for j in T_)), mean_K=float(np.mean([len(x) for x in Ss[h:]])), max_K=int(max(len(x) for x in Ss)),
               test_r2=r2(y.mean() + m.design(S, Xt) @ post), trace=lps[::max(1, T // 100)].tolist()); out["recovered"] = bool(out["exact"] and out["zmax"] <= 3)
    from sklearn.linear_model import LassoCV, ElasticNetCV
    for nm, mod in (("lasso", LassoCV(cv=5, n_jobs=1)), ("enet", ElasticNetCV(l1_ratio=[.2, .5, .8, .95], cv=5, n_jobs=1))):
        t0 = time.time(); mod.fit(X, y); out[nm] = dict(B.score(beta, mod.coef_, gam, None), wall=time.time() - t0, test_r2=r2(mod.predict(Xt)))
        out[nm]["exact"] = bool(out[nm]["fp"] == 0 and out[nm]["missed"] == 0 and not gam)
    Zo = np.c_[X[:, T_], (X[:, gam[0]] * X[:, gam[1]])[:, None]] if gam else X[:, T_]; po, ol, so = ols_sd(Zo - Zo.mean(0), yc, N); tr = np.r_[beta[T_], [gam[2]] if gam else []]
    out["oracle"] = dict(tp=k, fp=0, missed=0, max_err=float(np.abs(po[:k] - beta[T_]).max()), interaction=True if gam else None, exact=True, zmax=float((np.abs(po - tr) / so).max()),
                         test_r2=r2(y.mean() + (np.c_[Xt[:, T_], (Xt[:, gam[0]] * Xt[:, gam[1]])[:, None]] if gam else Xt[:, T_]) @ po - (Zo.mean(0) @ po)))
    out["oracle"]["recovered"] = out["oracle"]["zmax"] <= 3
    return out

TT = lambda reg: (3000 if "rho0.9" in reg else 0) or dict(p100=200, p250=400, p500=600, p1000=1200)[reg.split("_")[0]] if "n50" not in reg else 8000
if __name__ == "__main__":
    regs = sys.argv[1:] or sorted(B.REGIMES, key=lambda r: (("n50" in r), B.REGIMES[r]["p"], "int" in r))
    for reg in regs:  # one regime at a time, smaller first; results appended as each finishes
        with Pool(4) as pool: res = pool.map(one, [(reg, s, TT(reg) + (100 if "int" in reg else 0)) for s in range(5)], chunksize=1)
        with open("results/linreg_ours.jsonl", "a") as f:
            for r in res: f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
        print(reg, {k: (sum(bool(r[k]) for r in res)) for k in ("recovered", "exact")}, "fp", [r["fp"] for r in res], "fpn", [r["fp_nodes"] for r in res], "int", [r["interaction"] for r in res], "wall", round(np.mean([r["wall"] for r in res]), 1), flush=True)
