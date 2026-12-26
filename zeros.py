"""Every equation of a reference case that got probability exactly 0, and why.   python zeros.py CASE k/n   (coarse grid; the kinds do not depend on it)"""
import sys, collections, numpy as np, model as M, reference as R
c = int(sys.argv[1]); k, n = map(int, sys.argv[2].split("/")); X, y = R.data(c); G, T, P = R.space(X, y, *R.CASES[c][4:]); C = {}; Z = collections.Counter(); ex = {}; N = len(y)
for top, S in G[k::n]:
    if np.isfinite(R.exact(top, S, X, y, 0, C)): continue
    f = [e for e in S if M.nth(e)]
    if f: why = "free constant"
    else: D = np.array([M.ev(e, X, None) for e in S]).T; D = D - D.mean(0); q = np.linalg.svd(np.c_[np.ones(N) / N ** .5, D / np.linalg.norm(D, axis=0)], compute_uv=False); why = "terms linearly dependent (two ways to write one function)" if q[-1] < 1e-5 * q[0] else "NOT EXPLAINED"
    why = ("exp: " * top) + why; Z[why] += 1; ex.setdefault(why, []).append(" + ".join(map(M.show, S)))
print(f"case {c} part {k}/{n}: {len(G[k::n])} equations, zero: {dict(Z)}", {a: b[:4] for a, b in ex.items()})
