"""Checks of the time patch, run in the folder of the patched code:  python diag/time_check.py late | memo | same MAIN_NEXT_DIR | fuzz.   late and memo fail on the first draft (c5307ea)
late: the deadline passes while Peel is built, or in the scan.  memo: a scan cut by its part goes on when asked again, and a finished one is not repeated.  same: without a limit the scan is that of main-next.  fuzz: fits with limits of .3 to 12 s, all noise models: no crash, a finite answer"""
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.abspath(sys.argv[2] if sys.argv[1] == "scan" else os.getcwd())); import numpy as np, infer as I
def data(seed=1, n=1800): r = np.random.default_rng(seed); X = r.uniform(.5, 5, (n, 4)); return X, np.sin(X[:, 0] * X[:, 1]) * X[:, 2] + X[:, 3] / X[:, 0] + .05 * r.standard_normal(n) + 3 * X[:, 0]
def fresh(b): m = I.Model(*data()); m.budget, m.t_end = b, time.time() + b; return m
def late():
    J, W = I.Peel.__init__, I.Peel.waves
    def init(s, *a, **k): J(s, *a, **k); s.m.t_end = time.time() - .01
    def waves(s, R): s.m.t_end = time.time() - .01; return W(s, R)
    for name, f in (("__init__", init), ("waves", waves)): m = fresh(120); st = m.state(0, [(("x", 0), ())]); setattr(I.Peel, name, f); r = I.peel(m, st)[0]; I.Peel.__init__, I.Peel.waves = J, W; assert np.isfinite(r.lp) and r.lp >= st.lp; print("late in", name, "ok")
def memo():
    m = fresh(1e9); P = I.Peel(m, range(4)); t = time.time(); full = P.pursue(); T = time.time() - t; t = time.time(); assert I.Peel(m, range(4)).pursue() is full and time.time() - t < T / 2
    for share in (.02, .3, .7): m = fresh(share * T * 6); P = I.Peel(m, range(4)); m.t_end = time.time() + share * T * 6; a = m.part(6, P.pursue); m.t_end = time.time() + 1e6; b = I.Peel(m, range(4)).pursue(); print(f"cut at {share:.0%} of {T:.1f} s: {a.lp:.1f}, taken up again {b.lp:.1f}, whole {full.lp:.1f}"); assert b.lp > a.lp + 1 or a.lp >= full.lp - 1; assert b.lp > full.lp - 5
def scan(): out = []; [out.append((x.lp, repr(x.trees), x.v.tolist())) for s in (1, 2, 3) for m in [I.Model(*data(s, 600))] for x in [I.Peel(m, range(4)).pursue()]]; print(repr(out))
def same(): import subprocess as sp; a, b = (sp.run([sys.executable, os.path.abspath(__file__), "scan", d], capture_output=True, text=True, check=True).stdout for d in (os.getcwd(), sys.argv[2])); assert a == b and len(a) > 100; print("same scan as main-next on 3 sets")
def fuzz():
    import bench_unified as U; n = 0
    for i, b in enumerate(np.geomspace(.3, 12, 24)):
        X, y = data(i, 1800 if i % 2 else 300); r = np.random.default_rng(i); y, noise = [(y, "normal"), (np.exp(y / 9), "normal"), (r.poisson(np.exp(y / 6)).astype(float), "poisson")][i % 3]
        if i % 4 == 3: X = np.hstack([X, r.uniform(.5, 5, (len(y), 16))])
        q = U.fit(X, y, noise, seed=i, max_gb=8, budget=float(b))[1]; assert np.isfinite(q["st"].lp); n += 1
    print("fuzz", n, "fits ok")
if __name__ == "__main__": globals()[sys.argv[1]]()
