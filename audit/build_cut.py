"""Repair of the time limit (search-additive notes/time_C.patch): the deadline passes at different moments INSIDE the second Model.build of a fit; the answer must be finite, equal to its own score, not worse than before the build, and the fit must end soon.  usage: in the folder of the code, python build_cut.py 0 1 2 3"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, os.getcwd()); import infer as I
B, F = I.Model.build, I.Model.finite; r = np.random.default_rng(5)
def data(k): X = r.uniform(.5, 5, (1800, (2, 3, 4, 14)[k])); f = [lambda: np.sqrt(X[:, 0]) / (X[:, 1] + 1) * 3, lambda: np.sqrt(X[:, 0]) * X[:, 1] / X[:, 2], lambda: np.exp(-X[:, 0]) * X[:, 1] + X[:, 2] / X[:, -1], lambda: X[:, 0] / (1 + X[:, 1])][k](); return X, f + .05 * f.std() * r.standard_normal(1800)
for k in map(int, sys.argv[1:]):
    X, y = data(k); full = None
    for cut in (None, 0., .15, .4, .7, .95):
        T = {}
        def build(s, *a, **q):
            if "pt" not in s.__dict__: return B(s, *a, **q)
            T["lp"], pt = max(x.lp for x in s.cache.values()), s.pt; t = time.time()
            if cut is not None: s.t_end = t + cut * full
            B(s, *a, **q); s.t_end = min(s.t_end, time.time() + 5) if cut is None else s.t_end; T["build"], T["kept"], T["end"] = time.time() - t, s.pt is pt, s.t_end
        I.Model.build = build; m, _ = I.fast(X, y, budget=1e6); over = time.time() - T["end"] if T else 0; full = full or T.get("build")
        if not T: print("set", k, "no second build"); break
        m.budget = 100.; b = max(m.finite(), key=lambda x: x.lp); assert np.isfinite(b.lp) and b.lp >= T["lp"] - 1e-6 and abs(m.score(b.top, b.trees).lp - b.lp) < 5, (b.lp, T)
        print("set", k, "cut at", cut, "| second build %.1f s of %.1f, old pool kept %s | whole fit ended %.1f s after the deadline | score before %.1f, at the end %.1f" % (T["build"], full, T["kept"], over if cut is not None else 0, T["lp"], b.lp), flush=True)
