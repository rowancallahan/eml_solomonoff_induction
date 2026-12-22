"""Runs that hit the deadline: every scored state must carry its own prior, the answer must have the lp of a refit from its constants plus its prior.  The time is that of the whole fit (search, finiteness, polish, intercept test).  N28 = Breit-Wigner of new_forms, 1% noise (needs grid_mae.py: run it in a worktree of grid-mae).
usage: python check_deadline.py [SEED:SECONDS | N28/SEED:SECONDS:NOISE ...]   (one JSON row each)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np, bench_synth as S, infer as I, bench_unified as U
for a in sys.argv[1:]:
    seed, B, *nz = a.split(":")
    if seed.startswith("N28/"): import grid_mae as GM; X, y, _ = GM.data("new_forms", "N28 Breit-Wigner|0.01", int(seed[4:])); nz = nz[0]
    else: D = S.data(int(seed)); X, y, nz = D["X"], D["y"], D["noise"]
    t = time.time(); d = U.fit1(X, y, nz, budget=float(B)); secs = time.time() - t; m, b = d["m"], d["st0"]
    bad = [x for k, x in m.cache.items() if abs(x.lpr - m.lprior(*k)) > 1e-9]; m.t_end = np.inf
    m.budget = np.inf; b0 = max(m.finite(), key=lambda s: s.lev + m.lprior(s.top, s.trees)); l = m.fit(b.top, b.trees, b.v[1 + len(b.trees):])[0]; print(json.dumps(dict(seed=seed, budget=float(B), secs=round(secs, 2), late=secs > float(B), n_scored=len(m.cache), wrong_prior=len(bad), worst=round(max([x.lpr - m.lprior(x.top, x.trees) for x in bad], default=0.), 1),
        answer=U.key(b)[:150], lp=round(float(b.lp), 3), lp_refit=round(float(l + m.lprior(b.top, b.trees)), 3), best_with_more_time=round(float(b0.lev + b0.lpr), 3), intercept=bool(d["st"] is b))), flush=True)
