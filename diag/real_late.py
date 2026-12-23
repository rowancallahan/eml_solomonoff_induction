"""One fold of a real development set with TIMES x the budget, as in real_cv.py: where the time goes, and which scored states are finite on the box.   usage: WT= RCV=dir of real_cv.py python diag/real_late.py NAME CODEDIR SET FOLD TIMES F"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
name, code, n, fold, K, F = *sys.argv[1:5], float(sys.argv[5]), float(sys.argv[6]); sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert all(m.__file__.startswith(code + "/") for m in (U, M, I))
os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; assert fold[0] == "f"; np.seterr(all="ignore"); X, y, Z, z = C.split(n, fold); err = lambda st: float(np.mean((U.pred(st, Z) - z) ** 2) / np.mean((z - y.mean()) ** 2))
T0, now, log, ms, tabs = time.time(), [None], {}, {}, {}
def wrap(o, k, lp=None):  # inclusive seconds, calls, and the best score after each call
    f = getattr(o, k)
    def g(*a, **q): t = time.time(); r = f(*a, **q); L = log.setdefault(f"{now[0]} {k}", [0, 0., []]); L[0] += 1; L[1] += time.time() - t; lp and L[2].append((round((time.time() - T0) / F), round(lp(r), 1))); return r
    setattr(o, k, g)
wrap(I.Peel, "climb", lambda r: r.lp); wrap(I.Peel, "peel"); wrap(I.Peel, "local"); wrap(I.Peel, "clean", lambda r: r.lp); wrap(I, "run"); wrap(I.Model, "finite"); wrap(I.Model, "adopt"); hasattr(I.Peel, "pursue") and wrap(I.Peel, "pursue", lambda r: r.lp)
pe = I.peel
def peel(m, st, *a, **k): r = pe(m, st, *a, **k); tabs.setdefault(m.noise, {}).update(r[1]); return r
I.peel = peel; wrap(I, "peel", lambda r: r[0].lp); f1 = U.fit1
def fit1(X, y, nz, **k): now[0] = nz; t = time.time(); d = f1(X, y, nz, **k); ms[nz] = (d, k["budget"] / F, (time.time() - t) / F); return d
U.fit1 = fit1; d = U.fit(X, y, "normal", budget=.92 * 120 * K * F)[1]; st = d["st"]; print(f"{n} {fold} x{K:g} {name} F {F}: {d['noise']} lp {d['st0'].lp:.1f} error {err(st):.4f} seconds {(time.time() - T0) / F:.0f} raw {time.time() - T0:.0f} | {U.key(st)[:200]}")
for nz, (q, B, s) in ms.items():
    m = q["m"]; m.t_end = m.budget = np.inf; S = sorted({(x.top, x.trees): x for x in [*tabs.get(nz, {}).values(), *m.cache.values()] if np.isfinite(x.lp)}.values(), key=lambda x: -x.lp); C_ = {id(x) for x in m.cache.values()}; rk = next(i for i, x in enumerate(S) if m.finite([x])); fin = [bool(m.finite([x])) for x in S[:60]]
    if "DUMP" in os.environ: import pickle; pickle.dump(dict(noise=nz, lo=X.min(0), hi=X.max(0), y=(y.min(), y.max()), reported=q['st0'].lp, states=[(x.top, x.trees, x.v, x.lp, err(x)) for x in S]), open(f"{os.environ['DUMP']}_{nz}.pkl", "wb"))
    print(f"  {nz}: budget {B:.0f}, used {s:.0f}, sweeps {q['sweeps']}, trace {[round(v, 1) for v in m.trace]}, reported {q['st0'].lp:.1f} | scored on the way {len(S)}, best {S[0].lp:.1f}, finite among the best 60: {sum(fin)}; best finite: number {rk + 1}, lp {S[rk].lp:.1f}, error {err(S[rk]):.4f}, kept {id(S[rk]) in C_}")
    G = np.random.default_rng(0).uniform(X.min(0), X.max(0), (200_000, X.shape[1])); P = U.pred(S[0], G); print(f"    best state on 200,000 points of the box: {np.mean(~np.isfinite(P)):.1%} not finite, range {np.nanmin(P):.3g} .. {np.nanmax(P):.3g} (y {y.min():.3g} .. {y.max():.3g}), error on the test fold {err(S[0]):.4f} | {U.key(S[0])[:260]}")
    [print(f"    {k.split()[1]:8s} calls {c:5d} seconds {t / F:6.1f}", (L[:3] + ["..."] + L[-3:] if len(L) > 7 else L) or "") for k, (c, t, L) in log.items() if k.split()[0] == nz]
