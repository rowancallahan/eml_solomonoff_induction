"""Rao-Blackwell check on the sampler-check tiny set (exact posterior known): visit frequencies vs rb.py masses from the same chains.
usage: python rb_check.py [datasets...] > results/rb_tiny.jsonl.   Per dataset, SEEDS runs of graph_eml.run (headline moves) on the truncated target;
RMSE over seeds of the 5 most probable states' masses and of the top-coordinate inclusion, mean TV to the exact posterior."""
import sys, json, time, numpy as np, graph_eml as G
deep0 = G.Model.deep; import sampler_check as S; G.Model.deep = deep0  # sampler_check imports deep_moves, which replaces the headline deep move
import rb
SEEDS, SWEEPS = 10, 50

def one(i, sweeps=SWEEPS):
    X, y, noise = S.data(i); G.Model = S.Trunc; out = []
    for seed in range(SEEDS):
        t0 = time.time(); m, tr = G.run(X, y, noise, chains=4, sweeps=sweeps, seed=100 + seed); t1 = time.time()
        L = {k: s for k, s in m.cache.items() if k[1] in m.Sset and np.isfinite(s.lp)}; Z = np.logaddexp.reduce([s.lp for s in L.values()]); P = {s: np.exp(s.lp - Z) for s in L.values()}
        M, I, V = rb.rb(m, tr, burn=20); t2 = time.time()
        top = sorted(P, key=P.get, reverse=True)[:5]; tv = lambda E: .5 * sum(abs(E.get(s, 0) - P[s]) for s in P) + .5 * sum(w for s, w in E.items() if s not in P)
        ptop = sum(p for s, p in P.items() if s.top)
        out.append(dict(exact=[P[s] for s in top], visit=[V.get(s, 0) for s in top], rb=[M.get(s, 0) for s in top], tv_visit=tv(V), tv_rb=tv(M),
                        top_exact=ptop, top_visit=sum(w for s, w in V.items() if s.top), top_rb=I["top"], sec_chain=t1 - t0, sec_rb=t2 - t1, n_coords=len(I)))
    A = lambda k: np.array([o[k] for o in out]); rm = lambda k: np.sqrt(((A(k) - A("exact")) ** 2).mean(0))
    return dict(data=S.NAMES[i], sweeps=sweeps, seeds=SEEDS, top5_exact=A("exact")[0].round(4).tolist(), rmse_visit=rm("visit").round(4).tolist(), rmse_rb=rm("rb").round(4).tolist(),
                tv_visit=float(A("tv_visit").mean()), tv_rb=float(A("tv_rb").mean()), top_exact=float(A("top_exact")[0]),
                rmse_top_visit=float(np.sqrt(((A("top_visit") - A("top_exact")) ** 2).mean())), rmse_top_rb=float(np.sqrt(((A("top_rb") - A("top_exact")) ** 2).mean())),
                sec_chain=float(A("sec_chain").mean()), sec_rb=float(A("sec_rb").mean()))

if __name__ == "__main__":
    import multiprocessing as mp
    for r in mp.get_context("spawn").Pool(4).imap(one, [int(a) for a in sys.argv[1:]] or [0, 1, 3, 4]): print(json.dumps(r), flush=True)
