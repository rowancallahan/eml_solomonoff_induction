"""Diagnosis for the search misses of the p = 1000 series: does plain more search find the truth? No change of the code under test: existing parameters only, set from outside.
usage: python p1000_more.py CODE_DIR K N VARIANT LP_TRUTH REF_SECONDS HOST_FACTOR -> one JSON row. Normal noise model only (the truth's), whole budget.
VARIANT: base | seedS (chain seed S) | chains16 | expand (expansion forced, early stop on) | nostop (early stop off in every stage, expansion forced, 40 sweeps a stage) | nostop200 (same, 200 sweeps) | nostop16 (nostop + 16 chains)
t_truth: reference seconds until a state scoring >= LP_TRUTH - .01 was first scored (None: never)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path[:0] = [sys.argv[1], os.path.dirname(os.path.abspath(__file__))]; import json, time, resource, numpy as np, bench_unified as U, graph_eml as G, p1000 as P
k, n, var, lpt, ref, F = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]); X, y, Xt, _, ft, truth = P.data(k, n); kw, t0, hit = {}, time.time(), []
if var.startswith("seed"): kw["seed"] = int(var[4:])
if var in ("chains16", "nostop16"): kw["chains"] = 16
if var == "expand": G.T_BF = -G.INF  # the expanded stage always runs, early stop as usual
if var.startswith("nostop"):
    run0 = G.run; G.T_BF = -G.INF; G.run = lambda *a, **q: run0(*a, **(q | dict(stop=None, sweeps=200 if var == "nostop200" else 40)))
st0 = G.Model.state
def state(s, top, items):
    r = st0(s, top, items); r.lp >= lpt - .01 and not hit and hit.append((time.time() - t0, U.key(r))); return r
G.Model.state = state; d = U.fit1(X, y, "normal", budget=.92 * ref * F, **kw); raw = time.time() - t0; st = d["st"]; pr = U.pred(st, Xt); med = np.median(y); assert np.isfinite(pr).all()
print(json.dumps(dict(truth=truth, k=k, n=n, variant=var, secs=round(raw / F, 1), exact=bool(U.check(d, Xt, ft, 1e-6)[0]), lp=round(float(st.lp), 2), lp_truth=lpt, t_truth=hit and round(hit[0][0] / F, 1) or None, first=hit and hit[0][1][:80] or None,
                      mse=float(((pr - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=float(np.abs(pr - ft).mean() / np.abs(med - ft).mean()), K=len(st.trees), expanded=bool(d["expanded"]), sweeps=d["sweeps"], n_scored=d["n_scored"],
                      rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, key=U.key(st)[:200])), flush=True)
