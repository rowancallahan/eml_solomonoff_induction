"""dense_check.py on the synthetic family (family.py in FAMILY_DIR, open seeds): the dense linear state against the graph with the highest lp, both from a331ec8's model. usage: python dense_family.py ROWS.jsonl.. (mild-symbolic's mild_decide*: seed, model, lp, map, map_*)
Error: mean squared error on Xt against the noiseless ft / variance of ft, at most 1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, numpy as np; sys.path.append(os.environ["FAMILY_DIR"]); import family; from dense_check import dense; from multiprocessing import Pool
def job(r):
    D = family.draw(r["seed"]); lev, p = dense(D["X"], D["y"], D["Xt"]); T = D["meta"]["terms"]; return r | dict(gap=lev - r["lp"], dense=min(1., float(np.mean((p - D["ft"]) ** 2) / D["ft"].var())), mild=sum(t["seen"] and t["kind"] != "lin" for t in T), lin=sum(t["kind"] == "lin" for t in T), seen=sum(t["seen"] for t in T))
if __name__ == "__main__":
    R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; assert len({r["seed"] for r in R}) == len(R)
    with Pool(2) as P: R = P.map(job, R)
    m = lambda Q, f: float(np.mean([f(r) for r in Q])) if Q else float("nan"); pick = lambda r: r["dense"] if r["gap"] > 0 else r["map"]
    print("| part | sets | dense wins | by > 5 nats | error graph | error dense | error of the higher | sets it wins: graph / dense | right terms: graph | of them where dense wins | detectable mild terms | found by the graph | of them where dense wins |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    G = [("all", R)] + [(c, [r for r in R if r["cell"] == c]) for c in "LMN"] + [("N < p", [r for r in R if r["N"] < r["p"]]), ("N >= p", [r for r in R if r["N"] >= r["p"]]), ("linear terms <= 8", [r for r in R if r["lin"] <= 8]), ("linear terms > 8", [r for r in R if r["lin"] > 8])] + [(f"noise {s}", [r for r in R if r["noise"] == s]) for s in (.1, .3, 1.)]
    for n, Q in G:
        W = [r for r in Q if r["gap"] > 0]; mf = lambda q: sum(r["map_mild_found"] for r in q) if q and "map_mild_found" in q[0] else "-"
        print(f"| {n} | {len(Q)} | {len(W)} | {sum(r['gap'] > 5 for r in Q)} | {m(Q, lambda r: r['map']):.3f} | {m(Q, lambda r: r['dense']):.3f} | {m(Q, pick):.3f} | {m(W, lambda r: r['map']):.3f} / {m(W, lambda r: r['dense']):.3f} | {sum(r['map_right'] for r in Q)} | {sum(r['map_right'] for r in W)} | {sum(r['mild'] for r in Q)} | {mf(Q)} | {mf(W)} |")
    json.dump(R, open("results/dense_family.json", "w")); print("\nSets where dense wins: seed, cell, p, N, linear terms, detectable terms, noise, nats, error graph, error dense, graph right"); [print(r["seed"], r["cell"], r["p"], r["N"], r["lin"], r["seen"], r["noise"], round(r["gap"], 1), round(r["map"], 3), round(r["dense"], 3), r["map_right"]) for r in sorted(R, key=lambda r: -r["gap"]) if r["gap"] > 0]
