"""Where a reference case loses its stated share: today's fast answer turned into the exact posterior in four steps.   python gap.py CASE
1 stated by the fast answer; 2 + the equations of the space it never scored, at today's score; 3 + accurate integral, same prior (unit information at the fit), where one free constant allows it; 4 + the Cauchy prior on the free constants: exact.
Then the largest never-scored equations, with their lag in today's score and whether the search ever stood next to them."""
import sys, numpy as np, model as M, infer, reference as R; from scipy.special import logsumexp
case = int(sys.argv[1]); X, y = R.data(case); G, T, P = R.space(X, y, *R.CASES[case][4:]); m = M.Model(X, y); s0 = m.score(0, []).lev; C = {}
lpr = np.array([m.lprior(*q) for q in G]); E = np.array([R.exact(*q, X, y, 1, C) for q in G]); own = np.array([m.score(*q).lev for q in G]) - s0; one = [not t and sum(map(M.nth, S)) == 1 for t, S in G]
near = lpr + np.maximum(own, E) > (lpr + own).max() - 12; mid = np.array([R.unit(S, X, y) if a and k else e for (t, S), a, k, e in zip(G, one, near, E)]); mid = np.where(np.isfinite(mid), mid, E)
key = lambda top, S: (top, tuple(sorted(str(R.key(R.same(e), P)) for e in S))); K = {key(t, S): i for i, (t, S) in enumerate(G)}; f, _ = infer.fast(X, y, seed=0); F = f.finite(); got = {K[k] for q in F if (k := key(q.top * bool(q.trees), q.trees)) in K}
share = lambda l: np.exp(l - logsumexp(l[np.isfinite(l)])); b = int(np.argmax(lpr + own)); show = lambda i: "exp: " * G[i][0] + " + ".join(map(M.show, G[i][1])); I = sorted(got); h = np.full(len(G), -np.inf); h[I] = (lpr + own)[I]
print(f"case {case}: {show(b)}; scored {len(F)}, of the space {len(got)} of {len(G)}")
for n, l in (("fast, scored equations of the space", h), ("+ never scored, today's score", lpr + own), ("+ accurate integral, same prior", lpr + mid), ("+ Cauchy prior on constants = exact", lpr + E)): print(f"  {n}: {share(np.where(np.isnan(l), -np.inf, l))[b]:.3f}")
g = lpr + E; g2 = np.full(len(G), -np.inf); g2[I] = g[I]; print(f"  other order: exact scores on the scored equations alone {share(g2)[b]:.3f}"); p = share(g); q = share(lpr + own); N = [i for i in np.argsort(-p) if i not in got]
print(f"never scored: {p[N].sum():.3f} exact, {q[N].sum():.3f} at today's scores, {len(N)} equations; the first 12 hold {p[N[:12]].sum():.3f}")
S3 = {tuple(sorted(s.trees, key=repr)) for s in F if not s.top}; pool = set(f.pt)
for i in N[:12]:
    t, S = G[i]; sub = [M.show(S[j]) for j in range(len(S)) if tuple(sorted(S[:j] + S[j + 1:], key=repr)) in S3]
    print(f"  {show(i)}: exact {p[i]:.4f}, today {q[i]:.4f}, {(lpr + own)[b] - (lpr + own)[i]:.1f} nats behind; terms in the pool {sum(e in pool for e in S)} of {len(S)}; one-term-less neighbours scored: {len(sub)} of {len(S)}")
