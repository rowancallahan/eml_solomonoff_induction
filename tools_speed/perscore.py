import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, sys.argv[1]); import numpy as np, graph_eml as G
x = lambda j: ("x", j); out = {}
for N in (300, 10000):
    rng = np.random.default_rng(1); X = rng.uniform(.5, 3, (N, 5)); f = X[:, 0] * X[:, 1] / (1 + X[:, 2]) + X[:, 3]; y = f + .2 * rng.standard_normal(N); m = G.Model(X, y)
    S = {"linear K=3": [x(0), x(1), x(3)], "1 constant": [("exp", ("sc", x(0))), x(3)], "2 constants": [("div", ("mul", x(0), x(1)), ("sh", x(2))), ("exp", ("sc", x(0))), x(3)]}
    for name, tr in S.items():
        tr = tuple(sorted(tr, key=repr)); th = np.array([.5] * sum(map(G.nth, tr))); n = 200 if N == 300 else 20; t = time.perf_counter(); [m.fit(0, tr, th.copy()) for _ in range(n)]; a = (time.perf_counter() - t) / n
        t = time.perf_counter(); [m.lprior(0, tr) for _ in range(2000)]; b = (time.perf_counter() - t) / 2000; out[f"N={N} {name}"] = dict(fit_ms=round(1e3 * a, 3), lprior_us=round(1e6 * b, 1), lev=round(float(m.fit(0, tr, th.copy())[0]), 2))
print(json.dumps(out))
