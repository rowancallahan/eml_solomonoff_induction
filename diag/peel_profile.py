"""Where a fit spends its time. air = airfoil fold 0 (budget 110 s), else a family seed 810,000-810,099.
usage: GAUDIT= WT= RCV= python diag/peel_profile.py CODEDIR air|SEED [lines]     without `lines`: exclusive seconds per function; with it: seconds per statement (CODEDIR with one statement per line, ast.unparse)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, time, numpy as np; code, s = sys.argv[1:3]; sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert all(m.__file__.startswith(code + "/") for m in (U, M, I)); np.seterr(all="ignore")
if s == "air": os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y = C.split("ctr23_airfoil_self_noise", "f0")[:2]
else: assert 810_000 <= int(s) < 810_100; sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]
P = I.Peel; F = [(P, k) for k in "__init__ table solve back fwd entry pilots rest peel out local exact guess cols clean best waves pursue climb states".split()] + [(I, k) for k in "pairs pick peel run".split()] + [(M.Model, "fit"), (I.Model, "finite"), (I.Model, "build"), (I, "_lib")]
if sys.argv[3:]:
    import line_profiler; lp = line_profiler.LineProfiler()
    for k in "solve table entry peel waves guess clean best".split(): lp.add_function(getattr(P, k))
    lp.add_function(M.Model.fit); lp.add_function(I.pairs); lp.enable_by_count()
else:
    ex, n, st = {}, {}, []
    def wrap(o, k):
        f = getattr(o, k); nm = f"{o.__name__.split('.')[-1]}.{k}"
        def g(*a, **q):
            t = time.perf_counter(); st.append(0.); r = f(*a, **q); d = time.perf_counter() - t; c = st.pop(); ex[nm] = ex.get(nm, 0) + d - c; n[nm] = n.get(nm, 0) + 1
            if st: st[-1] += d
            return r
        setattr(o, k, g)
    [wrap(o, k) for o, k in F]
t = time.time(); d = U.fit(X, y, "normal", budget=110, seed=0, max_gb=8)[1]; T = time.time() - t; print(f"{s}: N {X.shape[0]}, p {X.shape[1]}, {T:.1f} s, lp {d['st0'].lp:.3f}, {U.key(d['st0'])[:80]}")
if sys.argv[3:]:
    lp.disable_by_count(); import linecache; Q = [(v * lp.get_stats().unit, h, fn[2], linecache.getline(fn[0], l).strip()) for fn, r in lp.get_stats().timings.items() for l, h, v in r]
    for v, h, f, c in sorted(Q, reverse=True)[:45]: print(f"{v:7.2f} s {100 * v / T:5.1f}% {h:8d} x  {f:9s} {c[:170]}")
else:
    for k in sorted(ex, key=lambda k: -ex[k]): print(f"  {k:14s} {n[k]:7d} calls {ex[k]:7.2f} s {100 * ex[k] / T:5.1f}%  {1e3 * ex[k] / n[k]:.3f} ms each")
    print(f"  not covered {T - sum(ex.values()):.2f} s")
