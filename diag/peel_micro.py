"""Factors for the speed plan, measured on real inputs of one fit (no change of the candidate).   usage: as peel_profile.py: CODEDIR air|SEED"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, time, collections, numpy as np; code, s = sys.argv[1:3]; sys.path[0] = code; import bench_unified as U, model as M, infer as I; np.seterr(all="ignore"); from time import perf_counter as pc
if s == "air": os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y = C.split("ctr23_airfoil_self_noise", "f0")[:2]
else: sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA; D = FA.draw(int(s)); X, y = D["X"], D["y"]
rng = np.random.default_rng(0); cap, fits, cnt = [], [], collections.Counter(); solve, lsq, mfit, gi = I.Peel.solve, M.least_squares, M.Model.fit, I.ginv
def sv(P, t, sw, F, Q, kmax=6, near=None):
    r = solve(P, t, sw, F, Q, kmax, near); cnt["solve near" if near else "solve"] += 1
    if not near and r and rng.random() < .05: cap.append((P, t, sw, F, Q, [i for i, _ in r]))
    return r
def ls(f, v, jac, **k):
    T = [0., 0, 0., 0]
    def f2(x): t = pc(); r = f(x); T[0] += pc() - t; T[1] += 1; return r
    def j2(x): t = pc(); r = jac(x); T[2] += pc() - t; T[3] += 1; return r
    t = pc(); o = lsq(f2, v, j2, **k); fits.append((pc() - t, *T, len(v), o.nfev >= k["max_nfev"], o.status)); return o
def g(A): cnt[f"size {len(A)}"] += 1; return gi(A)
I.Peel.solve, M.least_squares, I.ginv = sv, ls, g; U.fit(X, y, "normal", budget=60, seed=0, max_gb=8); I.Peel.solve, I.ginv = solve, gi
print(s, dict(cnt), "| add1 per solve %.1f" % (sum(v for k, v in cnt.items() if k[:4] == "size") / cnt["solve"])); a = np.array([z[:5] for z in fits]); w = np.array([z[6] for z in fits])
print("LM fits %d, %.1f s: residuals %.1f s in %d calls, Jacobians %.1f s in %d calls, rest (MINPACK, scipy) %.1f s | median calls %d, at the limit of calls %d fits with %.0f%% of the time" % (len(a), a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum(), a[:, 3].sum(), a[:, 4].sum(), a[:, 0].sum() - a[:, 1].sum() - a[:, 3].sum(), np.median(a[:, 2]), w.sum(), 100 * a[w, 0].sum() / a[:, 0].sum()))
cap = [cap[i] for i in rng.permutation(len(cap))[:60]]; T = collections.defaultdict(float); diff = [0., 0.]
V2 = {}; sq = lambda P: V2.setdefault(id(P), P.V ** 2)
def tick(k, f, n=3): best = min((lambda t: (f(), pc() - t)[1])(pc()) for _ in range(n)); T[k] += best * 1e3 / len(cap); return f()
for P, t, sw, F, Q, S in cap:
    sq(P)
    def build():
        A = np.empty((1 + len(P.V), P.n)); A[0] = F; np.multiply(P.V, F, out=A[1:]); A *= sw; r = t * sw; n0 = (A * A).sum(1)
        if Q.shape[1]: A -= (A @ Q) @ Q.T; r = r - Q @ (Q.T @ r)
        return A, (A * A).sum(1) if Q.shape[1] else n0, A @ r, r, n0
    h = F * sw
    def lazy():  # the same numbers from products with the constant V: no matrix A
        r = t * sw; r = r - Q @ (Q.T @ r); n0 = np.r_[h @ h, sq(P) @ (h * h)]; K = Q * h[:, None]; Z = np.vstack([K.sum(0), P.V @ K]); return n0 - (Z * Z).sum(1), np.r_[h @ r, P.V @ (h * r)], Z, r, n0
    A, n2, c, r, n0 = tick("build A, norms, A r (now)", build); m2, c2, Z, r2, _ = tick("same without A", lazy); ok = (n2 > 1e-7 * n0) & (n0 < 1e200); diff[0] = max(diff[0], np.max(abs(m2 - n2)[ok] / n2[ok])); diff[1] = max(diff[1], np.max(abs(c2 - c)[ok] / np.sqrt(n2[ok] * (r @ r))))
    tick("one Gram column (now)", lambda: A @ A[S[-1]]); R = r @ r; pen = I.LN2 * np.r_[6., P.pr] + P.L; k = len(S); Cc = np.array([A @ A[i] for i in S]).T; low = 1e-9 * R
    i = S[-1]; tick("one Gram column without A", lambda: np.r_[h @ (h * (P.V[i - 1] if i else 1)), P.V @ (h * h * (P.V[i - 1] if i else 1))] - Z @ Z[i])
    def one(S, C):
        J = I.ginv(C[S]) ; W = C @ J; d, u, R0 = n2 - I.rows(W, C), c - W @ c[S], R - c[S] @ J @ c[S]; v = np.where(ok & (d > 1e-7 * n2), P.cost(R0 - u * u / np.maximum(d, 1e-300), low) + pen, np.inf); v[S] = np.inf; return int(np.argmin(v)), v
    if k > 1:
        L = [([*S[:j], *S[j + 1:]], np.delete(Cc, j, 1)) for j in range(k)]; T["sets with swaps"] += 1 / len(cap); o = tick("all k swaps, one by one (now)", lambda: [one(a, b)[0] for a, b in L])
        def batch():  # all k leave-one-out sets at once, from one inverse
            B = np.linalg.inv(Cc[S]); W = Cc @ B; b = c[S] @ B; d = np.diag(B); base = n2 - (W * Cc).sum(1); u0 = c - W @ c[S]; D = base[:, None] + W * W / d; Uu = u0[:, None] + W * (b / d); R0 = R - c[S] @ b + b * b / d
            e = np.where(ok[:, None] & (D > 1e-7 * n2[:, None]), R0 - Uu * Uu / np.maximum(D, 1e-300), np.inf); e[S] = np.where(np.eye(k, dtype=bool), e[S], np.inf); v = P.cost(e, low) + pen[:, None]; v[~np.isfinite(e)] = np.inf; return list(np.argmin(v, 0))
        q = tick("all k swaps at once", batch); 
        for j, (a_, b_) in enumerate(zip(o, q)):
            v = one(*L[j])[1]; cnt["swaps"] += 1; cnt["other choice"] += a_ != b_; gap = v[b_] - v[a_]; cnt["other choice, cost differs > 1e-6 nats"] += bool(a_ != b_ and not gap < 1e-6); cnt["of these: badly conditioned set (> 1e8)"] += bool(a_ != b_ and not gap < 1e-6 and np.linalg.cond(Cc[S] / np.sqrt(np.outer(np.diag(Cc[S]), np.diag(Cc[S])))) > 1e8)
print("mean ms per solve (columns %d, rows %d):" % (len(cap[0][0].V) + 1, cap[0][0].n), {k: round(v, 3) for k, v in T.items()}, "| largest relative difference without A: norms %.1e, products %.1e" % tuple(diff))
print({k: v for k, v in cnt.items() if "swap" in k or "choice" in k or "condition" in k}); n = min(len(X), 300); f = 100; H = np.exp(1j * rng.uniform(0, 9, (64 * f, n))); a = np.exp(1j * rng.uniform(0, 9, (32, n))); now = lambda: 2 * np.abs(a @ H.T) ** 2
def par(): z = a @ H.T; return 2 * (z.real ** 2 + z.imag ** 2)
H4, a4 = H.astype("c8"), a.astype("c8")
def p32(): z = a4 @ H4.T; return 2 * (z.real ** 2 + z.imag ** 2)
b = lambda f: 1e3 * min((lambda t: (f(), pc() - t)[1])(pc()) for _ in range(5)); print("scan, one block: now %.1f ms, re^2 + im^2 %.1f ms, the same in complex64 %.1f ms (product alone %.1f / %.1f)" % (b(now), b(par), b(p32), b(lambda: a @ H.T), b(lambda: a4 @ H4.T)))

E_ = H[:32 * f]; two = lambda: (2 * np.abs(a @ E_.T) ** 2, 2 * np.abs(a @ E_.conj().T) ** 2)
def real(a, Er, Ei): p, q, u, v = a.real @ Er.T, a.real @ Ei.T, a.imag @ Er.T, a.imag @ Ei.T; return 2 * ((p - v) ** 2 + (q + u) ** 2), 2 * ((p + v) ** 2 + (u - q) ** 2)
Er, Ei = E_.real.copy(), E_.imag.copy(); x, z = two(), real(a, Er, Ei); assert all(np.allclose(i, j, rtol=1e-9, atol=1e-9) for i, j in zip(x, z)); e4 = Er.astype("f4"), Ei.astype("f4"); print("scan, both signs: now %.1f ms, four real products %.1f ms, in float32 %.1f ms" % (b(two), b(lambda: real(a, Er, Ei)), b(lambda: real(a4, *e4))))
