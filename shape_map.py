"""Adds the MAP subset to linear answers of arms L and B, without rerunning the search: linear.fit is deterministic in the seed, so the fit is repeated (seconds) and must reproduce the stored support.
usage: python shape_map.py IN.jsonl OUT.jsonl   -> rows whose mse / mae / right / K / key are those of the MAP subset; the inclusion > 3/4 numbers move to p75_*. All other rows unchanged."""
import shape_bench as SB, sys, json, numpy as np, linear as L
from multiprocessing import Pool
def redo(r):
    if r["arm"] not in ("L", "B") or not r.get("linear") or r["noise"] != "normal": return r
    X, y, _, Xt, ft, T, tol = SB.data(r["suite"], r["case"], r["seed"]); f = L.fit(X, y, seed=r["seed"] % 1000); m = f["m"]
    if " + ".join(f"x{j + 1}" for j in sorted(f["support"].tolist()))[:400] != r["key"]: return r | dict(map_note="answer of the graph search: already its MAP")
    S = sorted(int(j) for j in f["S"]); ix = np.array(S, int); b = np.zeros(m.p); G = m.L[f["h"][0]][0][:, ix]; b[ix] = m.coef(f["h"], S)[ix] if not f["h"][0] else np.linalg.solve(G.T @ G + np.eye(len(S)) / L.TAU[f["h"][1]], m.L[f["h"][0]][1][ix]); b /= m.sd
    mu = m.ym + (Xt - m.mu) @ b; med = np.median(y); A = np.c_[np.ones(len(Xt)), Xt[:, ix]]; right = set(S) == T if isinstance(T, set) else bool(np.abs(A @ np.linalg.lstsq(A, ft, rcond=None)[0] - ft).max() < tol * np.abs(ft).max()) and (T is None or len(S) <= T)
    return r | {"p75_" + k: r[k] for k in ("mse", "mae", "right", "K", "nodes", "key")} | dict(mse=float(((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=float(np.abs(mu - ft).mean() / np.abs(med - ft).mean()), right=right, K=len(S), nodes=len(S), key=" + ".join(f"x{j + 1}" for j in S)[:400], h=[int(v) for v in f["h"]])
if __name__ == "__main__":
    with Pool(2) as P, open(sys.argv[2], "w") as f: [f.write(json.dumps(r) + "\n") for r in P.imap(redo, map(json.loads, open(sys.argv[1])))]
