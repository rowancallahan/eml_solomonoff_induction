"""One v2 run with a time budget on a grid-mae run -> one row: recovery, squared and absolute error relative to the training median (in range, extrapolation), peak memory.
usage (cwd = a checkout of branch grid-mae with the graph_eml.py / bench_unified.py under test): python anytime.py SUITE CASE SEED REF_SECONDS HOST_FACTOR
The fit gets budget = 0.92 * REF_SECONDS * HOST_FACTOR raw seconds; secs = raw / HOST_FACTOR. Scores as notes/grid_mae.md: a non-finite prediction scores 1. exact = bench_unified.check at 1e-6 on the in-range points."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import json, time, resource, numpy as np, grid_mae as GM, bench_unified as U, bench_rand as BR, rand_like as L
s, c, k, ref, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); X, y, pts = GM.data(s, c, k); med = np.median(y)
if s == "random": noise = BR.FIT[(BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k)["meta"]["noise_family"]]
elif s in ("fair_term", "new_forms"): noise = L.cell(s, GM.CELL[s].index((c, k)))[4]
else: import grid_v2 as GV; noise = GV.data(s, c, k)[2]
t = time.time(); g, d = U.fit(X, y, noise, seed=k, budget=.92 * ref * F, max_gb=float(os.environ.get("MAX_GB", 8))); raw = time.time() - t; st = d["st"]; out = {}
for n, (Z, f) in zip(("in", "ex"), pts):
    if f is not None: pr = U.pred(st, Z); bad = not np.isfinite(pr).all(); out |= {"mse_" + n: 1. if bad else float(((pr - f) ** 2).mean() / ((med - f) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - f).mean() / np.abs(med - f).mean()), "nonfinite_" + n: bad}
print(json.dumps(dict(suite=s, case=c, seed=k, ref=ref, host_factor=F, secs=round(raw / F, 1), secs_raw=round(raw, 1), exact=bool(U.check(d, *pts[0], 1e-6)[0]), **out, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                      key=U.key(st)[:300], rule_noise=d["noise"], lp=round(float(st.lp), 2), expanded=bool(d["expanded"]), sweeps=d["sweeps"])), flush=True)
