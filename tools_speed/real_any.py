"""One v2 run with a time budget on a real data set of run_real.py (branch grid-mae; DEVELOPMENT data) -> one row. usage (cwd = grid-mae checkout with the code under test):
python real_any.py DATASET REF_SECONDS HOST_FACTOR     Scores as real_mae.py: error on the measured y relative to the training median, in-range test rows and the upper 30% of the main input."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import json, time, resource, numpy as np, bench_unified as U, run_real as R, data_papers as D
name, ref, F = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); X, y, j, tr, te, ex = R.split(*D.load(name)[:2]); med = np.median(y[tr])
t = time.time(); g, d = U.fit(X[tr], y[tr], "normal", budget=.92 * ref * F, max_gb=float(os.environ.get("MAX_GB", 8))); raw = time.time() - t; st = d["st"]; out = {}
for n, i in (("in", te), ("ex", ex)): pr = U.pred(st, X[i]); bad = not np.isfinite(pr).all(); out |= {"mse_" + n: 1. if bad else float(((pr - y[i]) ** 2).mean() / ((med - y[i]) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - y[i]).mean() / np.abs(med - y[i]).mean()), "nonfinite_" + n: bad}
print(json.dumps(dict(suite="real", case=name, seed=0, ref=ref, host_factor=F, n_train=len(tr), p=X.shape[1], secs=round(raw / F, 1), secs_raw=round(raw, 1), **out, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                      K=len(st.trees), key=U.key(st)[:300], rule_noise=d["noise"], lp=round(float(st.lp), 2), expanded=bool(d["expanded"]), sweeps=d["sweeps"])), flush=True)
