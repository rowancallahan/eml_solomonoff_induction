"""Full posterior against the MAP on the development real datasets (splits of run_real.py). usage: python preal.py NAME. Error against the measured y / MAE of median(y_train)."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, bench_unified as U, run_real as RR, data_papers as D
name = sys.argv[1]; assert name in RR.names(); t = time.time(); X, y, j, tr, te, ex = RR.split(*D.load(name)[:2]); r = U.fit(X[tr], y[tr], "normal")[1]; st = r["st"]; med = np.median(y[tr])
out = dict(suite="real", case=name, seed=0, N=len(tr), p=X.shape[1], fit_noise=r["noise"], key=U.key(st)[:300], mass=round(r["mass"], 4), n_scored=r["n_scored"])
for col, i in (("in", te), ("ex", ex)):
    mu, md, lo, hi, n = U.post(r, X[i]); base = np.abs(y[i] - med).mean()
    for arm, p in (("map", U.pred(st, X[i])), ("mean", mu), ("median", md)): e = np.abs(p - y[i]).mean() / base; out[f"{arm}_{col}"] = float(e) if np.isfinite(e) else None
    out |= {f"n_states_{col}": n, f"cover90_{col}": float(np.mean((y[i] >= lo) & (y[i] <= hi)))}
print(json.dumps(out | dict(secs=round(time.time() - t, 1))))
