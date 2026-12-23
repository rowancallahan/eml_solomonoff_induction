"""How often is the greedy regression of the peel beaten by a pair of columns? Search unchanged (a331ec8 + round2, scan off); every call of Peel.solve in the three pilots of the default is compared with the best of ALL pairs of columns.
A hit: the pair costs at least 3 nats less than the answer of solve. The 20 best hits of a law are then scored exactly, as the pilots' own answers are.   usage: BLOCK= GAUDIT= python diag/pair_count.py CODEDIR SEED|missed"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
code, s = sys.argv[1:3]; sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert I.__file__.startswith(code + "/"); sys.path.append(os.path.dirname(os.path.abspath(__file__))); import score_law as L; from printed import expr
if s == "missed": rng = np.random.default_rng(1); X = rng.uniform(1, 5, (1800, 5)); f = X[:, 0] * X[:, 1] * X[:, 2] * (1 / X[:, 4] - 1 / X[:, 3]); y = f + .1 * f.std() * rng.standard_normal(1800)
else: s = int(s); X, y = L.Z[f"{s}_X"], L.Z[f"{s}_y"]
hits, now, n, T = [], [None], [0, 0], [0., 0.]; solve, entry = I.Peel.solve, I.Peel.entry
def best_pair(P, t, sw, F, Q, sol):  # cost of sol, and the best pair: over all columns, and over the 60 best single ones
    A = np.r_[F[None], P.V * F] * sw; r = t * sw; n0 = (A * A).sum(1); bad = ~(n0 < 1e200); A[bad] = 0; n0[bad] = 0; A = A - (A @ Q) @ Q.T; r = r - Q @ (Q.T @ r); n2, c, R = (A * A).sum(1), A @ r, r @ r; ok = n2 > 1e-7 * n0; ok &= n2 > 0; low = 1e-9 * R; pen = I.LN2 * np.r_[6., P.pr] + P.L
    S = [i for i, _ in sol]; b = np.linalg.lstsq(A[S].T, r, rcond=None)[0]; c0 = P.cost(((r - b @ A[S]) ** 2).sum(), low) + pen[S].sum()
    k = np.flatnonzero(ok); G = A[k] @ A[k].T; nn, cc, pp = n2[k], c[k], pen[k]; det = np.outer(nn, nn) - G * G; good = det > 1e-7 * np.outer(nn, nn); q = (np.outer(cc ** 2, nn) + np.outer(nn, cc ** 2) - 2 * np.outer(cc, cc) * G) / np.where(good, det, 1); C = np.where(good, P.cost(np.maximum(R - q, low), low) + pp[:, None] + pp, np.inf)
    one = P.cost(R - cc ** 2 / nn, low) + pp; j = np.argsort(one); i, l = np.unravel_index(np.argmin(C), C.shape); sc = C[np.ix_(j[:60], j[:60])].min(); p = [k[i], k[l]]; return c0, C[i, l], sc, [(int(a), float(b)) for a, b in zip(p, np.linalg.lstsq(A[p].T, r, rcond=None)[0])], sorted(int(np.flatnonzero(j == a)[0]) for a in (i, l))
def sv(P, t, sw, F, Q, kmax=6, near=None):
    u = time.time(); sol = solve(P, t, sw, F, Q, kmax, near); T[0] += time.time() - u
    if near is None and sol: u = time.time(); n[0] += 1; c0, c1, c2, p, rk = best_pair(P, t, sw, F, Q, sol); T[1] += time.time() - u; now[0] = (c0 - c1, c0 - c2, p, rk, len(sol))
    return sol
def en(P, ctx, pilot, base, Z, Q0, kmax=6, it=2):
    now[0] = None; e = entry(P, ctx, pilot, base, Z, Q0, kmax, it)
    if e and now[0] and now[0][0] > 3: n[1] += 1; hits.append((e["c"] - now[0][0], now[0], ctx, len(hits)))
    return e
I.Peel.solve, I.Peel.entry = sv, en; m = I.Model(X, y, "normal"); m.t_end = I.INF; P = I.Peel(m, range(m.p)); out, u = [], time.time()
for a in (dict(rest=[("x", j) for j in range(m.p)]), {}, dict(icpt=False)): h0 = len(hits); rest = a.get("rest", []); out += P.peel(**a); hits[h0:] = [(*h[:3], rest) for h in hits[h0:]]
t_peel = time.time() - u; b0 = P.best(out); I.Peel.solve, I.Peel.entry = solve, entry; H = sorted(hits, key=lambda h: h[0])[:20]; b1 = P.best([(c, w[2], ctx, rest) for c, w, ctx, rest in H]) if H else None
r = dict(seed=s, p=m.p, columns=1 + len(P.E), solves=n[0], hits=n[1], hits60=sum(h[1][1] > 3 for h in hits), secs_solve=T[0], secs_pairs=T[1], secs_peel=t_peel, lp=b0.lp, key=U.key(b0), lp_pair=b1.lp if b1 else None, key_pair=U.key(b1) if b1 else None, ranks=[h[1][3] for h in H[:5]])
if s != "missed": r["right"] = L.grade(s, expr(b0, m.p))["right"]; r["right_pair"] = bool(b1 and L.grade(s, expr(b1, m.p))["right"])
print(json.dumps(r, default=lambda o: o.item()), flush=True)
