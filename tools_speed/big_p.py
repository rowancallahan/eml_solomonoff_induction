"""p > n must never fail: one budgeted v2 fit on (a) a core_linear cell (branch core-linear; needs its core_linear.py on the path), (b) a nonlinear truth at any p.
usage: python big_p.py CODE_DIR lin CELL SEED REF_SECONDS HOST_FACTOR | python big_p.py CODE_DIR nonlin P SEED REF_SECONDS HOST_FACTOR
nonlin: n = 200, X ~ N(0, 1), f = 1 + x4 - x8 + 1.5 exp(.8 x12), noise sd = sd(f) / sqrt(5). Scores: error against the noiseless mean on 2000 new rows, relative to the training median."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path[:0] = [sys.argv[1], os.path.dirname(os.path.abspath(__file__))]; import json, time, resource, numpy as np, bench_unified as U, graph_eml as G
kind, a, seed, ref, F = sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
if kind == "lin": import core_linear as CL; X, y, Xt, yt, ft, beta = CL.sim(CL.CELLS[a], seed); want = sorted(f"x{j + 1}" for j in np.flatnonzero(beta))
else:
    assert 700_000 <= seed < 710_000; rng = np.random.default_rng(seed); p = int(a); Z = rng.standard_normal((2200, p)); f = 1 + Z[:, 3] - Z[:, 7] + 1.5 * np.exp(.8 * Z[:, 11]); y = (f + f.std() / np.sqrt(5) * rng.standard_normal(2200))[:200]; X, Xt, ft = Z[:200], Z[200:], f[200:]; want = ["exp(c*x12)", "x4", "x8"]
t = time.time(); r = U.fit1(X, y, "normal", budget=.92 * ref * F, max_gb=float(os.environ.get("MAX_GB", 8))); raw = time.time() - t; st = r["st"]; pr = U.pred(st, Xt); med = np.median(y); bad = not np.isfinite(pr).all()
print(json.dumps(dict(kind=kind, case=a, seed=seed, n=len(y), p=X.shape[1], ref=ref, secs=round(raw / F, 1), secs_raw=round(raw, 1), mse=1. if bad else float(((pr - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=1. if bad else float(np.abs(pr - ft).mean() / np.abs(med - ft).mean()),
                      nonfinite=bad, right_terms=sorted(G.show(e) for e in st.trees) == want, K=len(st.trees), rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, key=U.key(st)[:300], lp=round(float(st.lp), 2), expanded=bool(r["expanded"]), sweeps=r["sweeps"])), flush=True)
