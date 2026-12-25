"""dense_fast.patch (evidence of all inputs by an SVD) against the N x N version.  usage: OLD=dir NEW=dir python check_dense_fast.py
Pass, fixed before the run: 1 `dense`, both noise models, also p > N, equal and constant columns: log evidence within 1e-6, fitted values within 1e-6 sd of y; 2 linear_only on 40 sets: the same chosen inputs, log posterior within 1e-6."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
def load(k):
    d = os.path.abspath(os.environ[k]); sys.path.insert(0, d); [sys.modules.pop(q, None) for q in ("infer", "model")]; import infer; sys.path.pop(0); assert infer.__file__.startswith(d + "/"); return infer
A, B = load("OLD"), load("NEW"); assert A is not B; g = [0., 0.]; n = 0
for N, p in ((200, 10), (100, 99), (100, 100), (100, 101), (60, 150), (30, 400), (1800, 10), (1200, 300)):
    for kind in ("plain", "equal", "constant", "all equal", "all constant"):
        for sd in (1e-6, .3, 30):
            r = np.random.default_rng([N, p, n]); X = r.normal(size=(N, p)) * r.uniform(.1, 9, p); q = p // 2
            if kind == "equal": X[:, :q] = X[:, :1]
            if kind == "constant": X[:, :q] = 3.
            if kind == "all equal": X[:] = X[:, :1]
            if kind == "all constant": X[:] = 3.
            z = X @ r.normal(size=p); z = (z - z.mean()) / max(z.std(), 1e-9) + sd * r.normal(size=N)
            for noise, y in (("normal", z), ("lognormal", np.exp(z / max(1, sd)))):
                a, b = [I.dense(I.Model(X, y, noise)) for I in (A, B)]; Z = X[:, [e[1] for e in a.trees]]; assert a.trees == b.trees and a.top == b.top
                e = abs(a.lev - b.lev); f = np.abs(a.v[0] - b.v[0] + Z @ (a.v[1:] - b.v[1:])).max() / z.std(); assert e < 1e-6 and f < 1e-6, (N, p, kind, sd, noise, e, f); g = [max(g[0], e), max(g[1], f)]; n += 1
print("1 PASS", n, "cases, largest difference: log evidence", g[0], "fitted values / sd", g[1], flush=True); m = every = 0
for s in range(40):
    r = np.random.default_rng(s); N, p = [(100, 8), (150, 40), (60, 100), (400, 20)][s % 4]; X = r.normal(size=(N, p)); b = r.normal(size=p) * (r.random(p) < (.15 if s % 8 < 4 else 1)); y = X @ b + (1 if s % 3 else 3) * r.normal(size=N)
    a, b = [max(I.fast(X, y, linear_only=True, seed=s)[0].finite(), key=lambda q: q.lp) for I in (A, B)]; assert a.trees == b.trees and abs(a.lp - b.lp) < 1e-6, s; m = max(m, abs(a.lp - b.lp)); every += len(a.trees) == p
print("2 PASS 40 linear-only sets, the same inputs in all; every input chosen in", every, "; largest difference of the log posterior", m)
