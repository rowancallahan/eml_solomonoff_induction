"""One linreg set with N = 50 (bench_linreg regimes, seeds 0-4), one arm, as in bench_unified.linreg but with the grid's time budget.   usage: python diag/arm_lin.py NAME CODEDIR REGIME SEED F"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
name, code, g, s, F = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]); sys.path[0] = code; import bench_unified as U, bench_linreg as BL, model as M; assert M.__file__.startswith(code + "/")
X, y, Xt, yt, beta, gamma = BL.sim(seed=s, **BL.REGIMES[g]); t = time.time(); d = U.fit1(X, y, "normal", chains=2, seed=s, budget=.92 * 120 * F, max_gb=8); secs = time.time() - t; st = d["st"]; f = Xt @ beta + (gamma[2] * Xt[:, gamma[0]] * Xt[:, gamma[1]] if BL.REGIMES[g].get("inter") else 0); mu = U.pred(st, Xt); f = f + (mu - f).mean()
T = {("x", int(j)) for j in np.flatnonzero(beta)} | ({("mul", *sorted((("x", int(gamma[0])), ("x", int(gamma[1]))), key=repr))} if BL.REGIMES[g].get("inter") else set())
print(json.dumps(dict(seed=f"{g}/{s}", arm=name, secs=round(secs / F, 1), F=F, lp=d["st0"].lp, key=U.key(st), right=set(st.trees) == T and not st.top, mse_in=float(((mu - f) ** 2).mean() / f.var())), default=lambda o: o.item()), flush=True)
