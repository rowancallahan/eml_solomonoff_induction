"""Checks of the shape code (graph_eml.py). usage: python check_shape.py prior | fast   (each < 1 min; asserts only)
prior: = lsub on linear graphs; symmetry and canonical form = brute force over slot permutations; M = number of distinct trees; the sum over an enumerated case (p = 3, depth <= 1) is at most 1, by formula and by listing sets.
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
        for k in range(p + 1): assert abs(G.lpset(tuple(x[:k]), p) + G.LN2 - G.lsub(k, p)) < 1e-9  # LN2: no other shape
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
if __name__ == "__main__": globals()[sys.argv[1]]()
