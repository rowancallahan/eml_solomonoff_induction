"""Whole calls of Peel.solve, current against changed, on the inputs of a real fit (every 25th call): time, and the true cost of the chosen subset.   usage: python diag/solve_replay.py CODE1 CODE2 air|real:NAME|SEED"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, importlib, numpy as np; from time import perf_counter as pc; c1, c2, s = sys.argv[1:4]; np.seterr(all="ignore"); L = []
for c in (c1, c2):
    [sys.modules.pop(m) for m in list(sys.modules) if m in ("infer", "model", "graph_eml", "bench_unified", "bench_suites")]; sys.path[0] = c; import bench_unified as U, infer as I; assert I.__file__.startswith(c + "/"); L.append((U, I))
if s == "air" or s[:5] == "real:": os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y = C.split("ctr23_airfoil_self_noise" if s == "air" else s[5:], "f0")[:2]
else: assert 810_000 <= int(s) < 810_100; sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]
(U, I), (_, J) = L; f1, f2, n, cap = I.Peel.solve, J.Peel.solve, 0, []
def sv(P, *a, **k):
    global n; n += 1; n % 25 or k.get("near") or cap.append((P, a, k)); return f1(P, *a, **k)
I.Peel.solve = sv; U.fit(X, y, "normal", budget=60, seed=0, max_gb=8); I.Peel.solve = f1; T = np.zeros((len(cap), 2)); g, same = [], 0
def cost(P, t, sw, F, Q, S):
    if not S: return 0.
    A = np.array([F * (P.V[i - 1] if i else 1.) * sw for i in S]); q = t * sw; A = A - (A @ Q) @ Q.T; q = q - Q @ (Q.T @ q); A = A / np.linalg.norm(A, axis=1)[:, None]; b = np.linalg.lstsq(A.T, q, rcond=1e-10)[0]; return P.cost(max(((q - b @ A) ** 2).sum(), 1e-9 * (q @ q)) / (q @ q), 1e-300 * 0 + max(((q - b @ A) ** 2).sum(), 1e-9 * (q @ q)) / (q @ q)) + sum(P.L + I.LN2 * (P.pr[i - 1] if i else 6.) for i in S)
for k, (P, a, q) in enumerate(cap):
    r = [None, None]
    for j in ((0, 1), (1, 0))[k % 2]: f = (f1, f2)[j]; f(P, *a, **q); t = pc(); r[j] = f(P, *a, **q); T[k, j] = pc() - t
    S = [[i for i, _ in x] for x in r]; same += sorted(S[0]) == sorted(S[1]); g.append(cost(P, *a[:4], S[0]) - cost(P, *a[:4], S[1]))
g = np.array(g); print(f"{s}: N {X.shape[0]} p {X.shape[1]}, {len(cap)} calls, {1e3 * T[:, 0].mean():.2f} -> {1e3 * T[:, 1].mean():.2f} ms, factor {T[:, 0].sum() / T[:, 1].sum():.2f} | same subset {same} | true cost lower by > 1 nat in {(g > 1).sum()}, higher in {(g < -1).sum()}; mean gain {g.mean():.2f} nats", flush=True)
