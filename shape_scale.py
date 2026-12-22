"""The same equation under two scales of its coefficients: g = N (every graph) and g on the grid N TAU (what the linear part uses). usage: python shape_scale.py ROWS.jsonl"""
import json, sys, numpy as np
import shape_bench as SB, linear as L, graph_eml as G, rand_diag as RD
J = {(r["arm"], r["suite"], r["case"], r["seed"]): r for r in map(json.loads, open(sys.argv[1]))}; W = [("nguyen", "nguyen7", 0), ("random", "rand_rand", 13), ("autofe", "linear", 1), ("fair_term", "fair_term", 93), ("random", "rand_classic", 50009), ("nguyen", "nguyen10", 0), ("rep_prod", "rep_prod", 780028), ("rep_fn", "rep_fn", 780026)]
for s, c, k in W:
    r = J["A", s, c, k]; X, y, *_ = SB.data(s, c, k); m = G.Model(X, y, r["noise"]); m.Pf = X[:48]; top, R = RD.parse(r["key"]); st = m.state(top, [(t, None) for t in R]); K = len(st.trees); N = m.N; d = len(st.v) - 1; e = m.res(top, m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]); q = e @ e / m.zz
    lev = lambda g: m.c0 + (N - 1 - d) / 2 * np.log1p(g) - (N - 1) / 2 * np.log1p(g * q); assert abs(lev(N) - st.lev) < 1e-6
    v = np.array([lev(N * t) for t in L.TAU]); mix = L.logsumexp(v) - np.log(len(v)); f = L.fit(X, y, seed=k % 1000); S = [t[1] for t in R] if all(t[0] == "x" for t in R) else None
    lin = max([L.logsumexp(f["m"].post(S)[0]) - np.log(1)] if S else [np.nan]); lz = f["logZ"] - G.LN2 * (1 + np.log2(1.25))
    print(f"{c} {k} N {N} N*rss/zz {N * q:.3f} | A eq: g=N {st.lp:.1f}, g on the tau grid {st.lpr + mix:.1f} (best tau {L.TAU[v.argmax()]}) | linear part logZ {lz:.1f}" + (f", same subset there {lin - G.LN2 * (1 + np.log2(1.25)):.1f}" if S else "") + f" | {r['key'][:50]}")
