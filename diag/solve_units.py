"""The regression step alone: its columns multiplied by random factors 10^u, u uniform in -W..W, must give the same subset (every 25th call of a real fit).   usage: python diag/solve_units.py CODE air|real:NAME|SEED"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, copy, numpy as np; c, s = sys.argv[1:3]; np.seterr(all="ignore"); sys.path[0] = c; import bench_unified as U, infer as I; assert I.__file__.startswith(c + "/")
if s == "air" or s[:5] == "real:": os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y = C.split("ctr23_airfoil_self_noise" if s == "air" else s[5:], "f0")[:2]
else: assert 810_000 <= int(s) < 810_100; sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]
f, n, cap = I.Peel.solve, 0, []
def sv(P, *a, **k):
    global n; n += 1; n % 25 or k.get("near") or cap.append((P, a, k)); return f(P, *a, **k)
I.Peel.solve = sv; U.fit(X, y, "normal", budget=60, seed=0, max_gb=8); rng = np.random.default_rng(0); out = []
for W in (1, 3, 6):
    same = 0
    for P, a, k in cap: Q = copy.copy(P); w = 10 ** rng.uniform(-W, W, len(P.V)); Q.V = P.V * w[:, None]; Q.V2 = None if P.V2 is None else Q.V ** 2; same += sorted(i for i, _ in f(P, *a, **k)) == sorted(i for i, _ in f(Q, *a, **k))
    out.append(f"10^+-{W}: {same} of {len(cap)}")
print(c.split("/")[-1], s, "same subset |", " | ".join(out), flush=True)
