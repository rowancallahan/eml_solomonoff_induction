"""One fit of one arm on one of the 360 laws, with the test's settings.   usage: BLOCK= GAUDIT= python diag/arm.py NAME CODEDIR SEED F     (CODEDIR: a checkout of a331ec8, or of it with a patch)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, resource, numpy as np, sympy as sp
name, code, s, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); here = os.path.dirname(os.path.abspath(__file__)); sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert all(m.__file__.startswith(code + "/") for m in (U, M, I)); sys.path.append(here)
import score_law as L; from printed import expr
X, y = L.Z[f"{s}_X"], L.Z[f"{s}_y"]; fits, f1 = [], U.fit1
def keep(*a, **k): fits.append(f1(*a, **k)); return fits[-1]
U.fit1 = keep; t = time.time(); d = U.fit(X, y, "normal", budget=.92 * 120 * F, seed=s + 1000 * int(os.environ.get("RESTART", 0)), max_gb=8)[1]; secs = time.time() - t; st = d["st"]; e = expr(st, X.shape[1]); size = lambda q: q.top + sum(len(M.nodes(e)) + M.nth(e) + 1 for e in q.trees)
r = dict(seed=s, arm=name, restart=int(os.environ.get("RESTART", 0)), secs=round(secs / F, 1), F=F, noise=d["noise"], lp=d["st0"].lp, size=size(st), key=U.key(st), expr=e, resid=float((y - U.pred(st, X)).std() / L.T[s]["sd"]), runs={q["noise"]: dict(trace=q["m"].trace, sweeps=q["sweeps"], expanded=bool(q["expanded"]), n=q["n_scored"], lp=q["st0"].lp) for q in fits})
print(json.dumps(r | L.grade(s, e), default=lambda o: o.item()), flush=True)
