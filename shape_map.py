"""Three ways to report ONE equation when arms L and B answer 'linear', without rerunning the search: linear.fit is deterministic in the seed, so it is repeated (seconds) and must reproduce the stored support.
usage: python shape_map.py IN.jsonl OUT.jsonl RULE [k]   (k: dense priced as size p; p75_* keeps the stored rule and price; RULE = the main numbers; the others stay as RULE_mse, RULE_right ..)
 joint: most probable (subset, dense term on / off), scales summed out, coefficients = posterior mean in that state; with the dense term on it is a dense equation with all p weights
 map: the subset of the single best (subset, dense, scales), its dense part dropped | p75: inputs with inclusion > 3/4"""
import shape_bench as SB, sys, json, numpy as np, linear as L
from multiprocessing import Pool
def redo(a):
    r, rule, dk = a; L.DENSE_K = False
    if r["arm"] not in ("L", "B") or not r.get("linear") or r["noise"] != "normal": return r
    X, y, _, Xt, ft, T, tol = SB.data(r["suite"], r["case"], r["seed"]); f = L.fit(X, y, seed=r["seed"] % 1000); m, h = f["m"], f["h"]; med = np.median(y)
    if " + ".join(f"x{j + 1}" for j in sorted(f["support"].tolist()))[:400] != r["key"]: return r | dict(map_note="answer of the graph search: already its MAP")
    if dk: L.DENSE_K = True; f = L.fit(X, y, seed=r["seed"] % 1000); m, h = f["m"], f["h"]  # the dense term priced as the size k = p
    lp, d, S, g = max(((L.logsumexp(g), d, S, g) for S, q in m.seen.items() for d, g in ((0, q[:1]), (1, q[1:]))), key=lambda t: t[0]); S = list(S); w = np.exp(g - lp); b = sum(w[i, t] * m.coef((i + d, t), S) for i in range(len(g)) for t in range(w.shape[1]))
    S1 = [int(j) for j in f["S"]]; b1 = np.zeros(m.p); G = m.L[h[0]][0][:, S1]; b1[S1] = np.linalg.solve(G.T @ G + np.eye(len(S1)) / L.TAU[h[1]], m.L[h[0]][1][S1])
    def score(V, b):
        V = sorted(V); mu = m.ym + (Xt - m.mu) @ (b / m.sd); A = np.c_[np.ones(len(Xt)), Xt[:, V]]; ok = set(V) == T if isinstance(T, set) else bool(np.abs(A @ np.linalg.lstsq(A, ft, rcond=None)[0] - ft).max() < tol * np.abs(ft).max()) and (T is None or len(V) <= T)
        return dict(mse=float(((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=float(np.abs(mu - ft).mean() / np.abs(med - ft).mean()), right=ok, K=len(V), nodes=len(V), key=" + ".join(f"x{j + 1}" for j in V)[:400])
    R = dict(joint=score(range(m.p) if d else S, b), map=score(S1, b1), p75={k: r[k] for k in ("mse", "mae", "right", "K", "nodes", "key")})
    return r | {f"{n}_{k}": v for n, q in R.items() for k, v in q.items() if k != "key"} | R[rule] | dict(dense=int(d), pdense=round(float(f["dense"]), 3), by_linear=True)
if __name__ == "__main__":
    with Pool(2) as P, open(sys.argv[2], "w") as f: [f.write(json.dumps(r) + "\n") for r in P.imap(redo, [(r, sys.argv[3], sys.argv[4:] == ["k"]) for r in map(json.loads, open(sys.argv[1]))])]
