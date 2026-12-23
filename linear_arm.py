"""python linear_arm.py OUT.jsonl LINEAR_ROWS.jsonl FIRST_SEED : the 50 pure linear development sets (cell L) of the 100 seeds from FIRST_SEED on; LINEAR_ROWS "-" (only when FIRST_SEED is not 810000): no comparison of scores.  GA = checkout of grid-audit.  One variant: infer.fast(linear_only=True) as it is in a331ec8 (normal noise).
rows: ours_linear (its best equation), ours_linear_own (its average over all scored states).  Prints also spike-and-slab's equation (boom5_x) under OUR default score."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import sys, json, re, time, numpy as np, decide as DE, loss as L, bench_unified as U; from math import log, lgamma; from scipy.special import logsumexp; from multiprocessing import Pool
A0 = int(sys.argv[3]); B = {} if sys.argv[2] == "-" else {r["seed"]: r["expr"] for r in map(json.loads, open(sys.argv[2])) if r["arm"] == "boom5_x"}; O = {r["seed"]: r["expr"] for r in map(json.loads, open("results/mild_ours_all.jsonl"))}
def one(s):
    D = L.F.draw(s); p, f = D["meta"]["p"], D["ft"]; t = time.time(); r = U.fit1(D["X"], D["y"], "normal", budget=110, seed=s, linear_only=True); st, m = r["st"], r["m"]; secs = time.time() - t; assert all(e[0] == "x" for e in st.trees)
    C = [c for c in m.cache.values() if c.lp > -np.inf]; w = np.array([c.lp for c in C]); w = np.exp(w - logsumexp(w)); a, b = 0., np.zeros(p)
    for q, c in zip(w, C): a += q * c.v[0]; np.add.at(b, [e[1] for e in c.trees], q * c.v[1:])
    er = lambda X, f: min(1., float(np.mean((a + X @ b - f) ** 2) / f.var())); o = dict(seed=s, status="ok", secs=round(secs, 2)); M = L.infer.Model(D["X"], D["y"])
    if not B: return [o | dict(arm="ours_linear", expr=DE.eq(st, p, D["X"]), k=len(st.trees)), o | dict(arm="ours_linear_own", own=dict(mse_in=er(D["Xt"], f), mse_ex=er(D["Xe"], D["fe"])))], dict(seed=s, step=None)
    sc = lambda e: M.score(0, tuple(("x", int(j) - 1) for j in sorted(set(re.findall(r"x(\d+)", e)), key=int))); u = sc(B[s]); lin = not re.search(r"x\d+\s*\*\*|x\d+\*x|log|exp|sin|cos|sqrt|/\s*x|x\d+/", O[s]); v = sc(O[s]) if lin else None; K = lambda q: len(q.trees)
    d = None if v is None else dict(k_ours=K(v), k_boom=K(u), total=u.lp - v.lp, evidence=u.lev - v.lev, prior=u.lpr - v.lpr, prior_boom=sum(q * (lgamma(K(z) + 1) - K(z) * log(p / 5)) for q, z in ((1, u), (-1, v))))  # prior_boom: the same step at ln(p / 5) per term
    return [o | dict(arm="ours_linear", expr=DE.eq(st, p, D["X"]), k=len(st.trees)), o | dict(arm="ours_linear_own", own=dict(mse_in=er(D["Xt"], f), mse_ex=er(D["Xe"], D["fe"])))], dict(seed=s, step=d)
if __name__ == "__main__":
    S = [s for s in range(A0, A0 + 100) if L.F.CELL[s % 20] == "L"]; assert len(S) == 50
    with Pool(4) as P: Q = P.map(one, S, chunksize=1)
    open(sys.argv[1], "w").write("".join(json.dumps(r) + "\n" for q, _ in Q for r in q)); json.dump([d for _, d in Q], open(sys.argv[1] + ".steps", "w"), default=float)
