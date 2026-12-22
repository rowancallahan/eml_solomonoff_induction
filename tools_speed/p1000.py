"""Nonlinear truths with few terms among p = 1000 inputs (the owner's priority: p > n never fails and finds them). Development seeds 760,000 up.
usage: python p1000.py CODE_DIR TRUTH(0-9) N SEED REF_SECONDS HOST_FACTOR -> one JSON row. X ~ U(.5, 3), noise sd = sd(f) / sqrt(5); test: 2000 new rows, noiseless; errors relative to the training median."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, sys.argv[1]); import json, time, resource, numpy as np, bench_unified as U
T = [("1 + x4 - x8 + 2 x12 x20", lambda x: 1 + x[4] - x[8] + 2 * x[12] * x[20]), ("x4 + x8 - x30 + 3 x12 / x20", lambda x: x[4] + x[8] - x[30] + 3 * x[12] / x[20]), ("1 + x4 - x8 + 1.5 exp(.8 x12)", lambda x: 1 + x[4] - x[8] + 1.5 * np.exp(.8 * x[12])),
     ("x4 - x8 + 4 sqrt(x12)", lambda x: x[4] - x[8] + 4 * np.sqrt(x[12])), ("x4 + x8 + 2 sin(2 x12)", lambda x: x[4] + x[8] + 2 * np.sin(2 * x[12])), ("x4 - x8 + x12 x20 x33", lambda x: x[4] - x[8] + x[12] * x[20] * x[33]),
     ("1 + x4 + 6 x12 / (1 + x20)", lambda x: 1 + x[4] + 6 * x[12] / (1 + x[20])), ("x4 - x8 + x30 + 5 exp(-x12)", lambda x: x[4] - x[8] + x[30] + 5 * np.exp(-x[12])), ("x4 - x8 + x12^2", lambda x: x[4] - x[8] + x[12] ** 2), ("x4 - x8 + 2 x12 sin(2 x20)", lambda x: x[4] - x[8] + 2 * x[12] * np.sin(2 * x[20]))]
k, n, seed, ref, F = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]); assert 760_000 <= seed < 770_000
rng = np.random.default_rng(seed); Z = rng.uniform(.5, 3, (n + 2000, 1000)); f = T[k][1](Z.T[np.r_[0, 0:1000]]); y = (f + f.std() / np.sqrt(5) * rng.standard_normal(n + 2000))[:n]; X, Xt, ft = Z[:n], Z[n:], f[n:]  # x[j] = input x_j, 1-based as printed
t = time.time(); _, d = U.fit(X, y, "normal", budget=.92 * ref * F, max_gb=float(os.environ.get("MAX_GB", 8))); raw = time.time() - t; st = d["st"]; pr = U.pred(st, Xt); med = np.median(y); bad = not np.isfinite(pr).all()
print(json.dumps(dict(truth=T[k][0], k=k, n=n, p=1000, seed=seed, ref=ref, secs=round(raw / F, 1), exact=bool(U.check(d, Xt, ft, 1e-6)[0]), mse=1. if bad else float(((pr - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=1. if bad else float(np.abs(pr - ft).mean() / np.abs(med - ft).mean()),
                      nonfinite=bad, rule=d["noise"], K=len(st.trees), rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, key=U.key(st)[:300], lp=round(float(st.lp), 2))), flush=True)
