"""python subset_check.py DECIDE_ROWS.jsonl : does ANY subset of the true terms score above our answer?  loss.py asked this only for all true and for all detectable terms.  GA as in loss.py.
Greedy add / delete / over the true terms on the exact log posterior, from the empty state and from the detectable terms (a lower bound on the best subset).  gain = best subset - ours, in nats; > 0: our search missed a better state."""
import os, sys, json, loss as L, numpy as np; from multiprocessing import Pool
def one(r):
    D = L.F.draw(r["seed"]); m = L.infer.Model(D["X"], D["y"]); T = D["meta"]["terms"]; n = len(T); memo = {}
    def f(S): S = frozenset(S); memo.setdefault(S, None); memo[S] = memo[S] or L.score(m, D, [T[i] for i in sorted(S)]); return memo[S]
    best = None
    for S in (frozenset(), frozenset(i for i in range(n) if T[i]["seen"])):
        while (q := max((S ^ {i} for i in range(n)), key=lambda q: f(q)[0])) and f(q)[0] > f(S)[0] + 1e-9: S = q
        if best is None or f(S)[0] > f(best)[0]: best = S
    return dict(seed=r["seed"], cell=r["cell"], p=r["p"], N=r["N"], k=r["k"], noise=r["noise"], ours=r["map"], subset=f(best)[1], o_seen=r["o_seen"], gain=f(best)[0] - r["lp"], n=len(best), n_ours=r["map_K"], terms=[T[i]["kind"] + str([j + 1 for j in T[i]["inputs"]]) for i in sorted(best)])
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 4))) as P: Q = P.map(one, [q for q in map(json.loads, open(sys.argv[1])) if q["model"] == "normal"], chunksize=1)
    print(len(Q), "sets; best subset above ours by > .5 nats:", sum(q["gain"] > .5 for q in Q), "| below by > .5:", sum(q["gain"] < -.5 for q in Q), "| mean error ours %.4f, best subset %.4f" % (np.mean([q["ours"] for q in Q]), np.mean([q["subset"] for q in Q])))
    for q in sorted(Q, key=lambda q: -q["gain"]):
        if q["gain"] > .5 or q["ours"] - q["subset"] > .05: print({k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()} if q["n"] < 9 else {k: round(v, 3) if isinstance(v, float) else v for k, v in q.items() if k != "terms"})
