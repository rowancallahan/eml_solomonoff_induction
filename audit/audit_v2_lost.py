"""Does v2 hold a truth and return something else? Same 16 fresh cases as audit_found_lost.py. Rank (by v2's own posterior score) of the first true structure among its 60 best.
usage: cd rand-bench-2 checkout; python audit_v2_lost.py K/N [FIRST LAST]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, random, resource; sys.path.insert(0, os.getcwd())
import numpy as np, bench_unified as U, bench_rand as BR, bench_classic as BC, new_forms as NF; from rand_like import box_data, RMS
np.seterr(all="ignore"); k, n = map(int, sys.argv[1].split("/")); C = [("rand", s) for s in (3003, 3005, 3008, 3009, 3012, 3015, 3020, 3021)] + [("new_forms", c) for c in ("N07 Weber-Fechner", "N14 Lennard-Jones 12-6", "N17 Beer-Lambert", "N28 Breit-Wigner", "N30 discharge", "N33 standing wave", "N36 norm in 3D", "N39 two products")]
for kind, c in (C[int(sys.argv[2]):int(sys.argv[3])] if len(sys.argv) > 2 else C)[k::n]:
    if kind == "rand": D = BR.sim_rand(c); X, y, Xc, fc, nz = D["X"], D["y"], D["Xt"], np.asarray(D["ft"], float), BR.FIT[D["meta"]["noise_family"]]; lim = (lambda top: np.inf) if D["meta"]["fam"] == "law" else (lambda top: BR.nroots(D["terms"], top))
    else: X, y, Xc, fc = box_data(lambda X: NF.NEW[c][0](*X.T), NF.NEW[c][1], RMS(random.Random(c).choice(list(BC.LVL))), seed=50); nz, lim = "normal", lambda top: np.inf
    t = time.time(); _, r = U.fit(X, y, nz, seed=0); secs = time.time() - t; m = r["m"]; ok = lambda st: bool(U.check(dict(r, st=st), Xc, fc, 1e-6)[0] and len(st.trees) <= lim(st.top))
    best = sorted((x for x in m.cache.values() if np.isfinite(x.lp)), key=lambda x: -x.lp)[:60]; i = next((i for i, x in enumerate(best) if ok(m.polish(x))), None)
    print(json.dumps(dict(pkg="v2", case=c, N=len(y), returned=ok(r["st"]), found_rank=i, gap=None if i is None else float(best[0].lp - best[i].lp), visited=len(m.cache), secs=round(secs, 1), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1), expr=U.key(r["st"])[:120], found=i is not None and U.key(best[i])[:120])), flush=True)
