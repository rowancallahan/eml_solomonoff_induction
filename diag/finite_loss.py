"""What a331ec8 loses because only the 30 best states of the regression move are kept: is the best scored state finite on the box, and how much better than the reported state is the best finite state it had scored?
usage: GAUDIT= WT= python diag/finite_loss.py CODEDIR SEED|REALSET F     (family seeds 810,000-810,099, real sets of the grid: first split)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
code, s, F = sys.argv[1], sys.argv[2], float(sys.argv[3]); sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert all(m.__file__.startswith(code + "/") for m in (U, M, I))
if s.isdigit(): assert 810_000 <= int(s) < 810_100; sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]; f = lambda st: float(min(1, np.mean((U.pred(st, D["Xt"]) - D["ft"]) ** 2) / D["ft"].var()))
else: os.chdir(os.environ["WT"] + "/new"); sys.path.append(os.getcwd()); import run_real as R, data_papers as DP; X, y, _, tr, te, _ = R.split(*DP.load(s)[:2]); X, y, Xt, yt = X[tr], y[tr], X[te], y[te]; f = lambda st: float(min(1, np.mean((U.pred(st, Xt) - yt) ** 2) / np.mean((yt - y.mean()) ** 2)))
tabs, pe = {}, I.peel
def peel(m, st, *a, **k): r = pe(m, st, *a, **k); tabs.setdefault(id(m), {}).update(r[1]); return r
I.peel = peel; ms, f1 = {}, U.fit1
def fit1(X, y, nz, **k): d = f1(X, y, nz, **k); ms[nz] = d; return d
U.fit1 = fit1; t = time.time(); d = U.fit(X, y, "normal", budget=.92 * 120 * F, seed=0, max_gb=8)[1]; out = dict(set=s, N=len(y), p=X.shape[1], secs=(time.time() - t) / F, noise=d["noise"], reported=d["st0"].lp, err=f(d["st0"]), key=U.key(d["st0"]), fits={})
for nz, q in ms.items():
    m = q["m"]; late = time.time() > m.t_end; m.t_end = m.budget = np.inf; C = [x for x in [*m.cache.values(), *tabs.get(id(m), {}).values()] if np.isfinite(x.lp)]; C.sort(key=lambda x: -x.lp); b = next(x for x in C if m.finite([x])); lo, hi = m.X.min(0), m.X.max(0); w = next(x for x in C if all(M.finite(e, lo, hi, th, 20_000) for e, th in x.items())); out["fits"][nz] = dict(best20=w.lp, err_best20=f(w), rank20=C.index(w), key20=U.key(w), err_best=f(C[0]), late=late, best=C[0].lp, best_finite=b.lp, answer=q["st0"].lp, err_best_finite=f(b), rank=C.index(b))
print(json.dumps(out, default=lambda o: o.item()), flush=True)
