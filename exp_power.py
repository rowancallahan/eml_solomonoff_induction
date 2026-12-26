"""Exp output: why today's score and the reference differ, and whether it can cost right answers.  Theory only: no fit of the package, no new data.   python exp_power.py
1. The reference cases 3, 4, 8: difference of the log evidence = penalty of the signal + volume of the prior + Laplace.
2. Known truths y = exp(output) on the inputs of the reference cases, noise 1 to 10%: expected scores (rss = misfit + sigma^2 (N - 1 - K)) of the truth and of the best linear-output rival, forward selection over the terms of the case, up to 25 terms, from four starts: nothing, the terms inside the exp, the best pair and the best triple that extends one of the 30 best pairs."""
import numpy as np, model as M, reference as R, evidence as E; from math import log
print("| case, equation | today - no term | reference - today | signal penalty | prior volume | Laplace and rest |\n|---|---|---|---|---|---|")
for c, T in ((3, [("sq", ("x", 1)), ("x", 0)]), (3, [("x", 0), ("x", 1)]), (4, [("exp", ("x", 1)), ("x", 0)]), (4, [("sq", ("x", 1)), ("x", 0)]), (8, [("x", 0)])):
    X, y = R.data(c); m = M.Model(X, y); n0 = m.score(0, []).lev; s = m.score(1, T); I = E.Integrand(m, s, "unit"); K = len(T); Z = m.design(s.trees, s.v[1 + K:])[:, 1:]; Zc = Z - Z.mean(0); N = m.N; b = s.v[1:1 + K]; lv = np.exp(s.v[0] + Z.mean(0) @ b)  # exp(a) at the centre of the terms
    ref = R.exact(1, s.trees, X, y, 1, {}) - (s.lev - n0); pen = (N - 1) / 2 * log(I.S / (I.rss + lv ** 2 * (Zc @ b) @ (Zc @ b) / N)); vol = -np.linalg.slogdet(I.Jb.T @ I.Jb)[1] / 2 + np.linalg.slogdet(Zc.T @ Zc)[1] / 2 + K * log(lv)
    print(f"| {c}, exp: {' + '.join(map(M.show, s.trees))} | {s.lev - n0:.1f} | {ref:+.1f} | {pen:+.1f} | {vol:+.1f} | {ref - pen - vol:+.1f} |")
def path(m, F, Fb, f, s2, start=(), Kmax=25):  # forward selection on the noiseless signal, scored with the expected rss -> [(K, misfit / tss, today, hyper)]
    N = m.N; fc = f - f.mean(); tss = fc @ fc + s2 * (N - 1); A = F - F.mean(1)[:, None]; A = A / np.linalg.norm(A, axis=1)[:, None]; B = A.copy(); r = fc.copy(); S, out = [], []
    for K in range(1, Kmax + 1):
        d = (B * B).sum(1); g = np.where(d > 1e-6, (B @ r) ** 2 / np.where(d > 1e-6, d, 1), 0); e = (r @ r - g + s2 * (N - 1 - K)) / tss; ok = d > 1e-6; sc = np.where(ok, (N - 1 - K) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * e) - M.LN2 * Fb, -np.inf); i = start[K - 1] if K <= len(start) else int(np.argmax(sc))
        if not ok.any(): break
        q = B[i] / np.linalg.norm(B[i]); r = r - q * (q @ r); B = B - np.outer(B @ q, q); S.append(i); e = (r @ r + s2 * (N - 1 - K)) / tss; out.append((S[:], (r @ r) / (fc @ fc), e))
    return out, tss
def starts(m, F, Fb, f, s2, own):  # best pairs of all, best triple on the 30 best pairs, by expected score
    N = m.N; fc = f - f.mean(); yy = fc @ fc; tss = yy + s2 * (N - 1); A = F - F.mean(1)[:, None]; A = A / np.linalg.norm(A, axis=1)[:, None]; C = A @ A.T; c = A @ fc; d = 1 - C * C; ok = d > 1e-6; ex = np.where(ok, (c[:, None] ** 2 + c ** 2 - 2 * C * np.outer(c, c)) / np.where(ok, d, 1), -np.inf)
    sc = -(N - 1) / 2 * np.log1p(N * np.where(ok, np.clip(yy - ex, 0, None) + s2 * (N - 3), np.inf) / tss) - M.LN2 * (Fb + Fb[:, None]); sc[np.tri(len(F), dtype=bool)] = -np.inf; I = [divmod(int(i), len(F)) for i in np.argsort(-sc.ravel())[:30]]; best = (-np.inf, None)
    for i, j in I:
        Q = np.linalg.qr(A[[i, j]].T)[0]; B = A - (A @ Q) @ Q.T; d = (B * B).sum(1); g = np.where(d > 1e-6, (B @ fc) ** 2 / np.where(d > 1e-6, d, 1), 0); v = -(N - 1) / 2 * np.log1p(N * np.clip(yy - ex[i, j] - g + s2 * (N - 4), 1e-300, None) / tss) - M.LN2 * (Fb + Fb[i] + Fb[j]); v[d <= 1e-6] = -np.inf; k = int(np.argmax(v)); best = max(best, (v[k], (i, j, k)), key=lambda t: t[0])
    return [(), own, I[0], best[1]]
print("\n| case, truth | rows | noise | right terms lead by, today (nats) | rival: terms, misfit / tss | lead with a prior on g | lead with the reference's exp prior |\n|---|---|---|---|---|---|---|")
for c, name, T, b in ((3, "exp(.5 x1 - .4 x2^2)", [("sq", ("x", 1)), ("x", 0)], (-.4, .5)), (4, "exp(x1 - x2^2)", [("sq", ("x", 1)), ("x", 0)], (-1., 1.)), (4, "exp(.5 x1 - .5 x2)", [("x", 0), ("x", 1)], (.5, -.5)), (4, "exp(.3 x1 + .3 x2 - .3 x3)", [("x", 0), ("x", 1), ("x", 2)], (.3, .3, -.3)), (4, "exp(.05 x1 + .05 x2)", [("x", 0), ("x", 1)], (.05, .05)), (4, "exp(.2 x1 + .2 x2)", [("x", 0), ("x", 1)], (.2, .2))):
    p, _, seed, *_ = R.CASES[c]; kind = R.CASES[c][4]
    for N in (60, 300):
        rng = np.random.default_rng(seed); X = rng.uniform(.5, 3, (N, p)); L, _ = R.terms(X, kind); F = np.array([M.ev(e, X, None) for e in L]); m = M.Model(X, X[:, 0]); Fb = np.array([M.bits([e], p, m.w) for e in L]) + m.P.root; eta = sum(q * M.ev(e, X, None) for q, e in zip(b, T)); f = np.exp(eta); fc = f - f.mean(); K = len(T); order = tuple(sorted(T, key=repr))
        for s in (.01, .03, .1):
            s2 = s * s * f.var(); own = tuple(L.index(e) for e in T); Q = [path(m, F, Fb, f, s2, a) for a in starts(m, F, Fb, f, s2, own)]; P = [q for a, _ in Q for q in a]; tss = Q[0][1]; e0 = s2 * (N - 1 - K) / tss; ev = lambda e, K: (N - 1 - K) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * e); hy = lambda e, K: M.hyper(N, N - 1, K, max(e, 1e-15))[2]; pri = [m.lprior(0, tuple(sorted((L[i] for i in S), key=repr))) for S, _, _ in P]; t0 = m.lprior(1, order)
            A = [ev(e, len(S)) + q for (S, _, e), q in zip(P, pri)]; H = [hy(e, len(S)) + q for (S, _, e), q in zip(P, pri)]; i = int(np.argmax(A)); lv2 = np.exp(2 * eta.mean()); ec = eta - eta.mean(); w = f - 0; J = np.array([w * M.ev(e, X, None) for e in order]).T; u = f / np.linalg.norm(f); J = J - np.outer(u, u @ J); Z = np.array([M.ev(e, X, None) for e in order]).T; Z = Z - Z.mean(0)
            ref = ev(e0, K) + (N - 1) / 2 * np.log((e0 + (1 - e0) / (1 + N)) / (e0 + lv2 * (ec @ ec) / N / tss)) - np.linalg.slogdet(J.T @ J)[1] / 2 + np.linalg.slogdet(Z.T @ Z)[1] / 2 + K * np.log(lv2) / 2
            print(f"| {c}, {name} | {N} | {s:.0%} | {ev(e0, K) + t0 - A[i]:+.1f} | {len(P[i][0])}, {P[i][1]:.4f} | {hy(e0, K) + t0 - max(H):+.1f} | {ref + t0 - A[i]:+.1f} |")
