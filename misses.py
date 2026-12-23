"""python misses.py DECIDE_ROWS STATES_DIR : every detectable mild term our default misses (sets of (a) in the family plan): price or search?  GA = checkout of grid-audit.
+term: our best state with the true term added, constants refitted, minus our reported score.  best with it: the best state found that holds the term, by greedy add / drop over our roots and the true terms, from two starts (our state + the term; the detectable terms).
without: the same without the term, at least our own state (0).  search: best with it > without + .5 nats.  price: the model itself prefers to leave it out."""
import os, sys, json, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, loss as L, small_terms as Z; from multiprocessing import Pool
def one(a):
    r, d = a; D = L.F.draw(r["seed"]); M = D["meta"]; T = M["terms"]; q = Z.one(dict(seed=r["seed"], arm="ours", status="ok", secs=0., expr=r["map_eq"])); miss = [t for t in q["terms"] if not t["got"]]
    if M["cell"] != "M" or M["k"] < 2 or not miss: return []
    z = pickle.load(open(f"{d}/{r['seed']}.pkl", "rb")); s = L.model.State(*z["states"][0]); assert not s.top and z["noise"] == "normal", "not additive"; m = L.infer.Model(D["X"], D["y"]); mine = {e: th for e, th in s.items()}; true = {i: L.tree(t) for i, t in enumerate(T)}; pool = {**{e: th for e, th in true.values()}, **mine}; memo = {}
    def f(S):
        S = frozenset(S)
        if S not in memo: E = tuple(sorted(S, key=repr)); l, v, _ = m.fit(0, E, np.array([c for e in E for c in pool[e]], float)); memo[S] = -np.inf if len(E) + sum(len(pool[e]) for e in E) + 1 >= m.N else l + m.lprior(0, E), v
        return memo[S][0]
    def climb(e0, has):  # best state with (or without) the term e0
        out = []
        for S in (frozenset(mine), frozenset(true[i][0] for i, q in enumerate(T) if q["seen"])):
            S = S | {e0} if has else S - {e0}
            while f(n := max((S ^ {e} for e in pool if e != e0), key=f)) > f(S) + 1e-9: S = n
            out.append(S)
        return max(out, key=f)
    out = []; assert abs(f(mine) - r["lp"]) < .5, (r["seed"], f(mine), r["lp"])
    for t in miss:
        e0 = true[t["i"]][0]; plus = f({*mine, e0}) - r["lp"]; best = climb(e0, True); no = max(f(climb(e0, False)), r["lp"]) - r["lp"]
        E = tuple(sorted(best, key=repr)); v = memo[best][1]; mu = m.design(E, v[1 + len(E):], D["Xt"]) @ v[:1 + len(E)]; b = f(best) - r["lp"]; sh = L.model.show
        out.append(dict(seed=r["seed"], p=M["p"], N=M["N"], k=M["k"], noise=M["noise"], term=t["text"], share=round(t["share"], 3), t=t["t"], inputs="; ".join(t["use"]), plus=round(float(plus), 1), best=round(float(b), 1), without=round(float(no), 1), why="SEARCH" if b > no + .5 else "price", err_ours=round(r["map"], 3), err_best=round(min(1., float(np.mean((mu - D["ft"]) ** 2) / D["ft"].var())), 3), added=" + ".join(sh(e) for e in best - set(mine))[:90], dropped=" + ".join(sh(e) for e in set(mine) - best)[:60]))
    return out
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 2))) as P: Q = sum(P.map(one, [(json.loads(l), sys.argv[2]) for l in open(sys.argv[1])], chunksize=1), [])
    import pandas as pd; q = pd.DataFrame(Q).sort_values(["why", "seed"]); print(q.to_string(index=False)); print(q.why.value_counts().to_dict())
