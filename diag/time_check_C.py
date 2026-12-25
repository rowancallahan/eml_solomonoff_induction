"""Checks of notes/time_C.patch, run in the folder of the code.   python diag/time_check_C.py build | adopt (fail without the patch) | clock K N (the time runs out at the first, middle and last call of every line that looks at the clock, part K of N: no crash, a finite answer) | same OUT (answers without a limit, to compare)"""
import os, sys, time as real, types, json; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.getcwd()); import numpy as np, infer as I, bench_unified as U; H = os.path.dirname(os.path.abspath(__file__)) + "/../data_start/"
def data(seed=1, n=300, p=3): r = np.random.default_rng(seed); X = r.uniform(.5, 5, (n, p)); return X, np.sqrt(X[:, 0]) * X[:, 1] / X[:, 2] + np.exp(-X[:, 0]) + .05 * r.standard_normal(n) + 1
class Clock:  # the real time; from call `jump` on 1e6 s later. sites: which line made which calls
    def __init__(s, jump=None): s.n, s.jump, s.sites = 0, jump, {}
    def time(s):
        s.n += 1; f = sys._getframe(1); s.jump is None and s.sites.setdefault((f.f_code.co_name, f.f_lineno), []).append(s.n); return real.time() + 1e6 * (s.jump is not None and s.n >= s.jump)
def use(c): I.time = U.time = c
def build():
    m = I.Model(*data(n=1800, p=4)); m.build(level=-1); pt = m.pt; L, end = I.library, [0]
    def lib(*a): r = L(*a); m.t_end = end[0] = real.time() + .5; return r  # the clock is still looked at right after it, in the old code too
    m.t_end = real.time() + 1e9; I.library = lib; m.build(); print(f"build ended {real.time() - end[0]:.1f} s after the deadline, old pool kept: {m.pt is pt}"); assert m.pt is pt
def adopt():
    m = [None]; n = [0]; P, F = I.peel, I.Model.fit
    def peel(q, st, *a, **k): r = P(q, st, *a, **k); q.t_end = real.time() - 1; m[0] = q; n[0] = 0; return r
    def fit(s, *a, **k): n[0] += 1; s.budget = 1e-9; return F(s, *a, **k)
    I.peel, I.Model.fit = peel, fit; I.fast(*data(), budget=60); print("fits in adopting after the time ran out:", n[0]); assert n[0] <= 4
def clock(K, N):
    for i, (X, y, noise) in enumerate([(*data(n=150), "normal"), (*data(2, 120, 14), "normal"), (data(3, 150)[0], np.random.default_rng(3).poisson(data(3, 150)[1] * 5).astype(float), "poisson")]):
        c = Clock(); use(c); U.fit(X, y, noise, seed=0, max_gb=8, budget=1e5); J = sorted({(v[k], q) for q, v in c.sites.items() for k in (0, len(v) // 2, -1) if v[k] > 2}); print("set", i, len(c.sites), "places,", len(J), "jumps:", *sorted({q[0] for _, q in J}), flush=True)
        for j, q in J[int(K)::int(N)]: use(Clock(j)); r = U.fit(X, y, noise, seed=0, max_gb=8, budget=1e5)[1]; assert np.isfinite(r["st"].lp), (j, q)
        print("set", i, "ok", flush=True)
def same(out):
    Z = np.load(H + "sin200.npz"); J = json.load(open(H + "sets.json"))["seeds"]["sin200"]; D = [(Z[f"{s}_X"], Z[f"{s}_y"]) for s in J[2:26:3]] + [data(s) for s in range(4)] + [data(9, 200, 14)]; f = open(out, "w")
    for X, y in D: q = U.fit(X, y, "normal", seed=0, max_gb=8)[1]; print(json.dumps([float(q["st"].lp), repr(q["st"].trees), q["st"].v.tolist(), q["logZ"], q["mass"], q["n_scored"], bool(q["m"].expanded)]), file=f, flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
