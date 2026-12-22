"""Checks of the shape code (graph_eml.py). usage: python check_shape.py prior | fast | scale   (each < 1 min; asserts only)
prior: = lsub on linear graphs (up to the constants); symmetry and canonical form = brute force over slot permutations; M = number of distinct trees; the sum over an enumerated case (p = 3, depth <= 1) is at most 1, by formula and by listing sets.
fast: the fast prior tables (pr1, pr2, nbr, tables, the deep labels) = differences of the exact prior."""
import sys, itertools, numpy as np, graph_eml as G
from math import lgamma
from fractions import Fraction
x = [("x", j) for j in range(9)]; rng = np.random.default_rng(0); lsum = lambda v: float(np.exp(np.asarray(v, float)).sum())
def ren(e, m): return ("x", m[e[1]]) if e[0] == "x" else (e[0], *[ren(c, m) if isinstance(c, tuple) else c for c in e[1:]])
def brute(e):  # canonical skeleton and symmetry over all slot permutations
    v = sorted(G.xvars(e)); F = [repr(G.canon(ren(e, dict(zip(v, q))))) for q in itertools.permutations(range(len(v)))]; b = min(F); return b, len(v), F.count(b)
def rtree(d, p):  # random tree
    o = rng.choice([*G.U, *G.B, "sc", "sh", "leaf", "leaf", "leaf"]) if d else "leaf"
    if o == "leaf": return ("1",) if rng.random() < .1 else x[rng.integers(p)]
    if o in ("sc", "sh"): return (o, rtree(d - 1, p)) if rng.random() < .7 else (o, rtree(d - 1, p), Fraction(int(rng.integers(1, 4)), 2))
    return (o, *[rtree(d - 1, p) for _ in range(2 if o in G.B else 1)])
def prior():
    for p in (1, 2, 5): 
        for k in range(p + 1): assert abs(G.lpset(tuple(x[:k]), p) + G.LN2 - G.lsub(k, p) - np.log1p(-np.exp(G.ldense(p)))) < 1e-9  # LN2: no other shape; ldense: the dense term's share
    T = [G.canon(rtree(3, 4)) for _ in range(4000)]; A, B = {}, {}
    for e in T: h, d, a = G.shape(e); b, d2, a2 = brute(e); assert (d, a) == (d2, a2), e; assert A.setdefault(h, b) == b and B.setdefault(b, h) == h, e
    print("shape = brute force on", len(set(T)), "trees,", len(A), "shapes")
    p, L = 3, [*x[:3], ("1",)]; D1 = {G.canon((u, a)) for u in (*G.U, "sc", "sh") for a in L} | {G.canon((b, a, c)) for b in G.B for a in L for c in L} | {("1",)}  # all roots of depth <= 1 besides x
    R = {}; [R.setdefault(G.shape(e)[0], []).append(e) for e in D1]; W = []
    for h, E in R.items():
        _, d, a = G.shape(E[0]); M = G.nfill(d, a, p); assert M == len(E), (h, M, E); fr = G.nth(E[0]) > 0; f = itertools.combinations_with_replacement if fr else itertools.combinations
        s = sum(np.exp(float(G.lset1(E[0], n, p))) * len(list(f(E, n))) for n in range(1, 9 if fr else len(E) + 1)); w = 2 ** -G.sbits(h); assert s <= w * (1 + 1e-9) and (fr or abs(s - w) < 1e-9), (h, s, w); W.append(s)
    e = np.zeros(len(W) + 1); e[0] = 1  # elementary symmetric polynomials: sum over sets of m different shapes
    for w in W: e[1:] += w * e[:-1].copy()
    lin = lsum([G.lsub(len(S), p) for k in range(p + 1) for S in itertools.combinations(range(p), k)]); assert abs(lin - 1) < 1e-9
    tot = sum(v * np.exp(G.lnum(m)) for m, v in enumerate(e)); assert tot <= 1; print(len(D1), "trees,", len(R), "shapes, sum of skeleton weights", round(sum(W), 4), "| sum over all sets", round(tot, 4))
    E = sorted(D1, key=repr); s2 = sum(np.exp(G.lpset(S, p)) for k in range(3) for S in itertools.combinations(E, k)); assert s2 <= tot; print("listed: all sets of <= 2 of them", round(s2, 4))
def fast():
    for seed, p in ((0, 2), (1, 4), (2, 10)):
        r = np.random.default_rng(seed); X = r.uniform(.5, 3, (120, p)); y = X[:, 0] * X[:, 1] + X[:, 1] * X[:, -1] + .1 * r.standard_normal(120); m = G.Model(X, y); m.build(level=1 if p > 2 else 2, keep=300); pool = [e for e in m.pt]
        for _ in range(12):
            S = [pool[i] for i in r.choice(len(pool), r.integers(0, 6), replace=False)] + [e for e in x[:2] + [G.canon(("mul", x[0], x[1])), G.canon(("sin", ("sc", ("ln", x[0]))))] if r.random() < .5]; S = tuple(sorted(set(S), key=repr)); n, k = m.cnt(S); l0 = m.lprior(0, S); p0, p1, p2 = m.pr0(n, k), m.pr1(n, k)[m.hE], m.pr2(n, k)
            for i in r.choice(len(m.pth), 30): 
                e = m.pt[m.tid[i]]; f = pool[r.integers(len(pool))]
                if e not in S: assert abs(p1[i] - p0 - m.lprior(0, S + (e,)) + l0) < 1e-6, (S, e)
                if e not in S and f not in S and f != e: assert abs(p2[m.hE[i], m.hix[G.shape(f)[0]]] - p0 - m.lprior(0, S + (e, f)) + l0) < 1e-6, (S, e, f)
            st = m.state(0, [(e, None) for e in S[:4]])
            if st.lev == -np.inf: continue
            nb, cur, E, kp = m.nbr(st, 0.); nT = len(pool)  # beta = 0: the prior alone
            for i in r.choice(len(nb), 60):
                if not np.isfinite(nb[i]): continue
                a, c = (i, None) if i < nT else (None, kp[i - nT]) if i < nT + len(kp) else ((i - nT - len(kp)) % nT, kp[(i - nT - len(kp)) // nT]); T = [e for j, e in enumerate(st.trees) if j != c] + ([pool[a]] if a is not None else [])
                assert abs(nb[i] - cur - m.lprior(0, T) + st.lpr) < 1e-6, (st.trees, T)
            t = G.table(m, st); I = np.argsort(t.pen - t.gain, kind="stable")[:5]
            for i in I: assert np.isfinite(t.gain[i]) and abs(t.pen[i] - st.lpr + m.lprior(0, tuple(e for e, _ in G.build(t, i)))) < 1e-6
        print("p", p, "pool", len(pool), "shapes", len(m.F))
def scale():
    """One scale rule: linear graph = linear part = multivariate t density; the tangent (Laplace) version against numerical integration over (a, b) for one root under the exp output (s2 in closed form)."""
    import linear as L; from math import log, pi
    r = np.random.default_rng(1); w = 0
    for N, p, sn in ((30, 5, .001), (100, 4, .01), (300, 8, 1.), (1000, 6, .1), (50, 200, .5)):
        X = r.uniform(.2, 3, (N, p)) @ (np.eye(p) + .5 * r.random((p, p)) / p); y = 5 + X[:, 0] - 2 * X[:, 1] + sn * r.standard_normal(N); m = G.Model(X, y); li = L.Linear(X, y)
        for k in range(5): S = sorted(r.choice(p, k, replace=False).tolist()); w = max(w, abs(m.state(0, [(("x", j), ()) for j in S]).lp + G.LN2 * (1 + np.log2(1.25)) - float(L.logsumexp(li.post(S)[0]))))
        if N > 100: continue
        S = [0, 1]; Q = np.linalg.qr(np.c_[np.ones(N), np.eye(N)[:, 1:]])[0][:, 1:]; Z = (X[:, S] - X[:, S].mean(0)) / X[:, S].std(0); z, n = Q.T @ y, N - 1; V = [np.eye(n) + t * (Q.T @ Z) @ (Q.T @ Z).T for t in L.TAU]
        ev = [lgamma(n / 2) - n / 2 * log(pi) - np.linalg.slogdet(v)[1] / 2 - n / 2 * np.log(z @ np.linalg.solve(v, z)) - log(N) / 2 - log(len(V)) for v in V]; assert abs(m.state(0, [(x[0], ()), (x[1], ())]).lev - G.logsumexp(ev)) < 1e-6
    assert w < 1e-8; print("graph = linear part, worst difference", w)
    U_ = np.linspace(-9, 9, 181); A, B_ = np.meshgrid(U_, U_, indexing="ij")
    for noise, top, N, sn in (("normal", 1, 50, .05), ("normal", 1, 100, .5), ("normal", 1, 100, 1.5), ("normal", 1, 300, 3.), ("lognormal", 0, 50, .3), ("lognormal", 0, 200, .05), ("poisson", 0, 50, 1), ("poisson", 0, 200, 10), ("poisson", 1, 100, 1)):  # poisson: sn scales the mean
        X = r.uniform(.2, 3, (N, 1)); mu = lambda a, b: np.exp(a + b * X[:, :1]) if top else a + b * X[:, :1]; f = mu(.5, .7)[:, 0]; y = f + sn * r.standard_normal(N) if noise == "normal" else f * np.exp(sn * r.standard_normal(N)) if noise == "lognormal" else r.poisson(sn * f).astype(float)
        m = G.Model(X, y, noise); st = m.state(top, [(x[0], ())]); _, v, J = m.fit(top, (x[0],), np.zeros(0)); J = -J; q = J[:, 0] / np.linalg.norm(J[:, 0]); C = J[:, 1] - q * (q @ J[:, 1]); c = np.sqrt(C @ C / N)  # C / c: the standardised tangent column
        e = m.res(top, (v[0] + v[1] * X[:, 0])); Lc = np.linalg.cholesky(np.linalg.inv(J.T @ J) * (1 if noise == "poisson" else e @ e / N)); T = np.array(v)[:, None] + Lc @ np.array([A.ravel(), B_.ravel()]); M = mu(*T); ok = (M > 0).all(0); T, M = T[:, ok], M[:, ok]; z = y[:, None]; k = (N + 1) / 2
        if noise == "poisson": from scipy.special import gammaln; ll = (z * np.log(M) - M - gammaln(z + 1)).sum(0) - .5 * log(2 * pi); lt = [G.logsumexp(ll - (c * T[1]) ** 2 / t / 2 - .5 * log(2 * pi * t) + log(c)) for t in L.TAU]  # c b ~ N(0, tau); a: unit information, as in Model.lev
        else: rss = ((z - M) ** 2 if noise == "normal" else (np.log(z) - np.log(M)) ** 2).sum(0); lt = [G.logsumexp(lgamma(k) - k * log(pi) - .5 * log(t) + log(c) - k * np.log(rss + (c * T[1]) ** 2 / t)) - (np.log(y).sum() if noise == "lognormal" else 0) for t in L.TAU]  # c b ~ N(0, tau s2), da |Ja| / sqrt N, ds2 / s2
        num = float(G.logsumexp(np.array(lt))) - log(len(L.TAU)) + 2 * log(U_[1] - U_[0]) + log(np.linalg.det(Lc)) + log(np.linalg.norm(J[:, 0]) / np.sqrt(N)); print(noise, "exp" if top else "plain", "output, N", N, "level", sn, "tangent", round(st.lev, 2), "integral", round(num, 2), "" if ok.all() else f"({(~ok).mean():.1%} of the grid outside mu > 0)"); assert abs(num - st.lev) < 1, (num, st.lev)
if __name__ == "__main__": globals()[sys.argv[1]]()
