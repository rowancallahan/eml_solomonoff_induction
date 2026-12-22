"""Why is the answer linear where speed (arm A) finds a nonlinear equation? For every data set whose B answer came from the linear part: gate = best gain of ONE nonlinear root over the MAP linear graph (starts the search above 3 nats);
score(A's equation) - score(linear), both under B's price: > 0 = the gate stopped a better-scoring equation, < 0 = the price / evidence prefers linear. Both prices of the dense term. usage: python shape_trace.py ROWS.jsonl OUT.jsonl"""
import sys, json, numpy as np, shape_bench as SB, linear as L, graph_eml as G, rand_diag as RD
from multiprocessing import Pool
def go(v):
    a, b = v["A"], v["B"]; s, c, k = b["suite"], b["case"], b["seed"]; X, y, nz, Xt, ft, T, tol = SB.data(s, c, k); out = dict(case=c, seed=k, p=X.shape[1], N=len(y), A_linear=a["linear"], A_noise=a["noise"], A_key=a["key"][:80], A_mse=a["mse"], B_mse=b["mse"])
    m = G.Model(X, y, a["noise"]); m.Pf = X[:48]; top, R = RD.parse(a["key"]) if a["key"] else (0, []); st = m.state(top, [(t, None) for t in R]); out["lp_A"] = round(float(st.lp), 1)
    for flag in (False, True):
        L.DENSE_K = flag; f = L.fit(X, y, seed=k % 1000); n = G.Model(X, y, "normal"); lz = f["logZ"] - G.LN2 * (1 + np.log2(1.25)); g = G.beyond(n, f)
        q = [(L.logsumexp(z), d, S) for S, w in f["m"].seen.items() for d, z in ((0, w[:1]), (1, w[1:]))]; lp, d, S = max(q, key=lambda t: t[0]); out |= {("k_" if flag else "bit_") + n_: v_ for n_, v_ in dict(gate=round(float(g), 1), logZ=round(float(lz), 1), A_minus_linear=round(float(st.lp - lz), 1), dense=d, terms=len(S), pdense=round(float(f["dense"]), 2)).items()}
    return out
if __name__ == "__main__":
    R = {}; [R.setdefault((r["suite"], r["case"], r["seed"]), {}).__setitem__(r["arm"], r) for r in map(json.loads, open(sys.argv[1]))]; V = [v for v in R.values() if len(v) == 3 and v["B"].get("by_linear")]
    with Pool(2) as P, open(sys.argv[2], "w") as f: [(f.write(json.dumps(r) + "\n"), f.flush()) for r in P.imap(go, V)]
