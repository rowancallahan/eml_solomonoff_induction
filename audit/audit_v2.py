"""Checks 4 + 5 on v2 itself. usage: cd rand-bench-2 checkout; python audit_v2.py front SUITE N | big CASE SEED | suite SUITE CASE SEED
front: v2 on N of its own non-exact rows: is the truth among its 20 best scored structures (the courtesy 'any PySR front member' gives)?  big / suite: one stored row again, with time and peak memory printed."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, random, resource, itertools, types; sys.path.insert(0, os.getcwd())
import numpy as np, bench_unified as U, bench_rand as BR, rand_like as RL, bench_classic as BC
np.seterr(all="ignore")
def draw(s, c, k):  # -> X, y, Xt, ft, noise, root limit(top)
    if s == "random": D = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k); return D["X"], D["y"], D["Xt"], D["ft"], BR.FIT[D["meta"]["noise_family"]], (lambda top: np.inf if D["meta"]["fam"] == "law" else BR.nroots(D["terms"], top)), k
    assert s == "fair_term"; X, y, Xt, ft, nz, _, seed = RL.cell(s, list(itertools.product(BC.T, (0, 1, 2))).index((c, k))); return X, y, Xt, ft, nz, (lambda top: np.inf), seed
def fit(s, c, k):
    X, y, Xt, ft, nz, lim, seed = draw(s, c, k); t = time.time(); _, r = U.fit(X, y, nz, seed=seed); secs = time.time() - t
    good = lambda st: U.check(dict(r, st=st), Xt, ft, 1e-6)[0] and len(st.trees) <= lim(st.top); return r, good, secs
mode = sys.argv[1]
if mode == "front":
    s, n = sys.argv[2], int(sys.argv[3]); R = [r for r in map(json.loads, open(f"results/grid_v2_{s}.jsonl")) if not r["exact"] and r["status"] == "ok"]
    for r in random.Random(f"front {s}").sample(R, n):
        q, good, secs = fit(s, r["case"], r["seed"]); m = q["m"]; best = sorted((x for x in m.cache.values() if np.isfinite(x.lp)), key=lambda x: -x.lp)[:20]; hit = [i for i, x in enumerate(best) if good(m.polish(x))]
        print(json.dumps(dict(mode=mode, suite=s, case=r["case"], seed=r["seed"], pick=bool(good(q["st"])), rank_of_truth=hit[:1], n_scored=len(m.cache), secs=round(secs, 1))), flush=True)
elif mode == "big":
    c, k = sys.argv[2], int(sys.argv[3]); q, good, secs = fit("random", c, k); print(json.dumps(dict(mode=mode, case=c, seed=k, exact=bool(good(q["st"])), secs=round(secs, 1), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2), key=U.key(q["st"])[:120])), flush=True)
else:
    import grid_v2 as V; sys.modules.setdefault("bench", types.SimpleNamespace(TARGETS={})); s, c, k = sys.argv[2], sys.argv[3], int(sys.argv[4]); X, y, noise, Xg, fg, tol = V.data(s, c, k); t = time.time(); _, r = U.fit(X, y, noise, seed=k)
    print(json.dumps(dict(mode=mode, suite=s, case=c, seed=k, exact=bool(U.check(r, Xg, fg, tol)[0]), secs=round(time.time() - t, 1), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))), flush=True)
