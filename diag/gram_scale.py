"""The regression of the peel inverts the Gram matrix of the chosen columns without scaling them (pinv, cut-off 1e-15). With columns of very different size the cut-off removes well determined directions. How often, and how wrong is the cost?
Every 10th solve of a real fit: the cost solve expects for its choice in each add, against an exact regression on scaled columns.   usage: GAUDIT= WT= RCV= python diag/gram_scale.py CODEDIR air|SEED|real:NAME"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, collections, numpy as np; code, s = sys.argv[1:3]; sys.path[0] = code; import bench_unified as U, model as M, infer as I; np.seterr(all="ignore")
if s == "air" or s[:5] == "real:": os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y = C.split("ctr23_airfoil_self_noise" if s == "air" else s[5:], "f0")[:2]
elif s[:2] == "85": Z = np.load(os.environ["BLOCK"] + "/block.npz"); X, y = Z[s + "_X"], Z[s + "_y"]
else: assert 810_000 <= int(s) < 810_100; sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]
solve, n, T, bad = I.Peel.solve, 0, collections.Counter(), []
def pinv(G): u, d, vt = np.linalg.svd(G); k = d > 1e-15 * d.max(); return vt.T[:, k] @ (u[:, k] / d[k]).T, int((~k).sum())
def best(A, n2, c, R, ok, pen, P, S, scale):  # the best further column given S, as add1 does it -> cost claimed, index, directions cut
    G = A @ A[S].T; z = 1 / np.sqrt(n2[S]) if scale else np.ones(len(S)); J, cut = pinv(G[S] * np.outer(z, z)); J = J * np.outer(z, z); W = G @ J; d, u, R0 = n2 - (W * G).sum(1), c - W @ c[S], R - c[S] @ J @ c[S]
    v = np.where(ok & (d > 1e-7 * n2), P.cost(R0 - u * u / np.maximum(d, 1e-300), 1e-9 * R) + pen, np.inf); v[S] = np.inf; i = int(np.argmin(v)); return v[i], i, cut
def sv(P, t, sw, F, Q, kmax=6, near=None):
    global n; r = solve(P, t, sw, F, Q, kmax, near); n += 1
    if n % 10 or near or len(r) < 2: return r
    A = np.r_[F[None], P.V * F] * sw; q = t * sw; n0 = (A * A).sum(1); big = ~(n0 < 1e200); A[big], n0[big] = 0, 0; A = A - (A @ Q) @ Q.T; q = q - Q @ (Q.T @ q); n2, c, R = (A * A).sum(1), A @ q, q @ q; ok = n2 > 1e-7 * n0; pen = I.LN2 * np.r_[6., P.pr] + P.L; S = [i for i, _ in r]; hit = False
    def true(S): B = A[S] / np.sqrt(n2[S])[:, None]; b = np.linalg.lstsq(B.T, q, rcond=1e-10)[0]; return P.cost(((q - b @ B) ** 2).sum(), 1e-9 * R) + pen[S].sum()
    for j in range(len(S)):
        K = S[:j] + S[j + 1:]; v, i, cut = best(A, n2, c, R, ok, pen, P, K, False); w, l, _ = best(A, n2, c, R, ok, pen, P, K, True); T["adds"] += 1
        if cut and np.isfinite(v) and np.isfinite(w): e = v - (true(K + [i]) - pen[K].sum()); g = true(K + [i]) - true(K + [l]); T["directions cut"] += 1; T["claimed cost wrong by > 1 nat"] += abs(e) > 1; T["another column"] += i != l; T["truly worse column, > 1 nat"] += g > 1; T["scaled: claimed cost wrong by > 1 nat"] += abs(w - (true(K + [l]) - pen[K].sum())) > 1; hit |= g > 1; bad.append(g)
    T["solves"] += 1; T["solves hit"] += hit; return r
I.Peel.solve = sv; d = U.fit(X, y, "normal", budget=100, seed=0, max_gb=8)[1]; print(s, "N %d p %d lp %.1f" % (*X.shape, d["st0"].lp), dict(T), "loss of the choice, nats: median %.1f, largest %.1f" % (np.median(bad), np.max(bad)) if bad else "", flush=True)
