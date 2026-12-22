import os, sys, cProfile, pstats
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path[:0] = [sys.argv[1], os.getcwd()]; import numpy as np, bench_unified as U
if sys.argv[2] == "p1000": import p1000 as P; X, y = P.data(8, 200)[:2]
elif sys.argv[2] == "n10k": rng = np.random.default_rng(770_000); X = rng.uniform(.5, 3, (10_000, 5)); f = X[:, 0] * X[:, 1] / (1 + X[:, 2]) + X[:, 3]; y = f + f.std() / np.sqrt(20) * rng.standard_normal(10_000)
else: rng = np.random.default_rng(3); X = rng.uniform(.5, 3, (1000, 6)); f = X[:, 0] ** 2 * X[:, 1] - X[:, 2]; y = f + f.std() / np.sqrt(20) * rng.standard_normal(1000)
pr = cProfile.Profile(); pr.enable(); U.fit1(X, y, "normal", budget=float(sys.argv[3])); pr.disable(); st = pstats.Stats(pr); tot = st.total_tt
rows = sorted(((tt, ct, nc, f"{os.path.basename(fn)}:{ln} {name}") for (fn, ln, name), (cc, nc, tt, ct, _) in st.stats.items()), reverse=True)[:22]
print("total %.1f s" % tot); [print("%5.1f%% own  %5.1f%% cum  %8d calls  %s" % (100 * tt / tot, 100 * ct / tot, nc, n[:70])) for tt, ct, nc, n in rows]
