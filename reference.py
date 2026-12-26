"""The slow reference: the exact posterior on a small, fully enumerated space, beside today's score and today's fast answer.  Spaces, truths, seeds: notes/reference_cases.md, fixed there before the first run.
python reference.py test | CASE [OUT]     Exact target = model.py with g = N and two additions (theory.md): exp output: exp(a) has the flat prior of the linear intercept, b ~ N(0, g sd^2 / exp(2a) (Z'Z)^-1); free constant: Cauchy(0, SCALE) in units of its subtree
(c * t: 1 / range of t; c + t: mean |t|), so a change of the units of x changes nothing.  Everything is relative to the equation without terms.  Integrals on grids, every one done twice (finer and wider grid); the difference is the stated error."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time, itertools, numpy as np, model as M, infer; from math import log, lgamma, pi; from scipy.special import logsumexp
SCALE, LN2 = 5., log(2)
CASES = {1: (2, 30, 1, lambda X, e: 3 + .3 * X[:, 0] + .9 * e, "sym3", 2), 2: (2, 30, 1, lambda X, e: 3 + .6 * X[:, 0] * X[:, 1] + .6 * e, "sym3", 2), 3: (2, 30, 1, lambda X, e: np.exp(.2 + .5 * X[:, 0] - .4 * X[:, 1] ** 2) + .1 * e, "sym3", 2),
         4: (10, 60, 104, lambda X, e: (f := np.exp(X[:, 0] - X[:, 1] ** 2)) + .05 * f.std() * e, "pairs", 2), 5: (10, 100, 105, lambda X, e: X[:, 0] - X[:, 1] + .5 * X[:, 2] + e, "unary", 3),
         6: (1, 40, 106, lambda X, e: 2 * X[:, 0] / (1.5 + X[:, 0]) + .05 * e, "const", 2), 7: (1, 40, 107, lambda X, e: np.sin(2.3 * X[:, 0]) + .2 * e, "const", 2), 8: (1, 40, 108, lambda X, e: np.exp(-.8 * X[:, 0]) + .05 * e, "const", 2)}  # inputs, rows, seed, truth, terms, most roots
def data(case):
    p, N, seed, f, *_ = CASES[case]; rng = np.random.default_rng(seed); X = rng.uniform([.5, .6], [2., 3.], (N, 2)) if case < 4 else rng.uniform(.5, 3, (N, p)); y = f(X, rng.standard_normal(N)); return X, y - min(0, y.min() - .05) if case < 4 else y
def key(e, P): return M.canon(e) if M.nth(e) else infer.fkey(M.ev(e, P, None))
def terms(X, kind):  # one tree per class a + b t: the cheapest; finite on the box
    p = X.shape[1]; lo, hi = X.min(0), X.max(0); x = [("x", j) for j in range(p)]; L = {1: x + [("1",)]}; un = [u for u in M.U]
    for n in (2, 3): L[n] = [(u, a) for u in un for a in L[n - 1]] + [(b, a, c) for b in M.B if n == 3 for a in L[1] for c in L[1] if b not in M.COMM or repr(a) <= repr(c)]
    T = L[1] + L[2] + L[3] if kind in ("sym3", "const") else x + [(u, a) for u in un for a in x] + ([("mul", a, c) for a in x for c in x if repr(a) < repr(c)] + [("div", a, c) for a in x for c in x if a != c]) * (kind == "pairs"); out = {}
    P = np.r_[X, np.random.default_rng(0).uniform(lo, hi, (16, p))]
    for t in sorted(T, key=lambda t: M.bits([t], p, .5)):
        if M.finite(t, lo, hi, iter(())) and (k := key(t, P)) is not None: out.setdefault(k, t)
    F = [(u, ("sc", a)) for a in x for u in ("exp", "sin", "cos")] + [(u, ("sh", a)) for a in x for u in ("ln", "inv", "sqrt", "sq", "cube", "sin")] if kind == "const" else []; return list(out.values()) + F, P  # cos(x + c) is sin(x + c')
def grid(e, X, n, scale):  # a term with one free constant: columns on the quantile grid of its prior (0 where not finite on the box), log weights
    if e[0] == "sin" and e[1][0] == "sh":  # periodic in c: the Cauchy density folded onto one period, exactly
        v = M.ev(e[1][1], X, None); c = 2 * pi * np.arange(n) / n; q = scale * np.abs(v).mean(); F = np.sin(c[:, None] + v); w = np.tanh(min(q, 300.)) / (1 - np.cos(c) / np.cosh(min(q, 300.))); return F - F.mean(1)[:, None], np.log(w / n)
    u = (np.arange(n) + .5) / n; t = scale * np.tan(pi * (u - .5)); o, (h, a) = e; v = M.ev(a, X, None); c = t / np.ptp(v) if h == "sc" else t * np.abs(v).mean(); lo, hi = v.min(), v.max(); z = c[:, None] * v if h == "sc" else c[:, None] + v
    ok = (lo + c > 0 if o in ("ln", "sqrt") else (lo + c > 0) | (hi + c < 0) if o == "inv" else z.max(1) < 700 if o == "exp" else np.ones(n, bool)); F = np.where(ok[:, None], M.U[o](np.where(ok[:, None], z, 1.)), 0.); F = F / np.maximum(np.abs(F).max(1), 1e-300)[:, None]; return F - F.mean(1)[:, None], np.where(ok, -log(n), -np.inf)  # each row scaled to 1: exp(700) squared would overflow and remove the equation
def linear(A, B, y, N, g):  # log evidence of K = 1 (B None) or 2 columns for all rows of A (x all rows of B); centred
    yy = y @ y; a, ya = (A * A).sum(1), A @ y
    if B is None: ex, K = np.where(a > 1e-24 * a.max(), ya ** 2 / np.where(a > 0, a, 1), -np.inf), 1
    else: b, yb, C = (B * B).sum(1), B @ y, A @ B.T; d = np.outer(a, b) - C * C; ok = d > 1e-10 * np.outer(a, b); ex, K = np.where(ok, (ya[:, None] ** 2 * b + yb ** 2 * a[:, None] - 2 * C * np.outer(ya, yb)) / np.where(ok, d, 1), -np.inf), 2
    return np.where(np.isfinite(ex), (N - 1 - K) / 2 * np.log1p(g) - (N - 1) / 2 * np.log1p(g * np.clip(1 - np.where(np.isfinite(ex), ex, 0) / yy, 0, 1)), -np.inf)
def expout(Z, y, g, nb, w):  # exp output, K = 1, 2, 3 constant-free columns: b on a grid of nb points per axis, +- w sd around the maximum of its marginal, exp(a) on 41 points per b
    from scipy.optimize import minimize
    N, K = Z.shape; Z = Z - Z.mean(0); G = Z.T @ Z; R = np.linalg.cholesky(np.linalg.inv(G)); yy = y @ y; h = (N + K) / 2
    def marg(c):  # c: rows, b = R c;  log of the integral over exp(a)
        eta = c @ (Z @ R).T; top = eta.max(1); E = np.exp(eta - top[:, None]); q = (c * c).sum(1) * np.exp(-2 * top) / g; A = (E * E).sum(1) + q; b = E @ y; m0 = np.maximum(b / A, 0); s = np.sqrt(np.maximum(yy - b * b / A, 1e-12 * yy) / A / (2 * h - 1)); lo = np.maximum(m0 - 10 * s, 0); hi = m0 + 10 * s; v = np.linspace(0, 1, 61); m = lo[:, None] + (hi - lo)[:, None] * v
        l = K * np.log(np.maximum(m, 1e-300)) - h * np.log(yy - 2 * m * b[:, None] + m * m * A[:, None]); W = np.ones(61); W[[0, -1]] = .5; return logsumexp(l + np.log(W), axis=1) + np.log((hi - lo) / 60) - (K + 1) * top  # exp(a) = m exp(-top)
    if y.mean() <= 0: return -np.inf
    s0 = np.linalg.lstsq(np.c_[np.ones(N), Z @ R], np.log(np.maximum(y, .05 * y.mean())), rcond=None)[0][1:]; best = min((minimize(lambda c: -marg(c[None])[0], c0, method="BFGS") for c0 in (s0, 0 * s0)), key=lambda r: r.fun); c0 = best.x; H = np.empty((K, K)); d = 1e-3 * (1 + np.abs(c0)).max(); I = np.eye(K) * d; f = lambda c: marg(np.atleast_2d(c))[0]
    for i in range(K):
        for j in range(K): H[i, j] = -(f(c0 + I[i] + I[j]) - f(c0 + I[i] - I[j]) - f(c0 - I[i] + I[j]) + f(c0 - I[i] - I[j])) / (4 * d * d)
    ev, U = np.linalg.eigh(H); S = U / np.sqrt(np.maximum(ev, .05)); t = np.linspace(-w, w, nb); T = np.array(np.meshgrid(*[t] * K, indexing="ij")).reshape(K, -1).T
    I_ = logsumexp(marg(c0 + T @ S.T)) + K * log(t[1] - t[0]) + np.linalg.slogdet(S)[1]; yc = y - y.mean()  # b = R c: |R| cancels |Z'Z|^(1/2)
    return I_ - K / 2 * log(2 * pi * g) + lgamma(h) - lgamma((N - 1) / 2) + (K + 1) / 2 * LN2 + (N - 1) / 2 * log(yc @ yc) - log(2 * pi / N) / 2
def exact(top, T, X, y, fine, cache, scale=SCALE):
    N = len(y); g = N; yc = y - y.mean(); f = [e for e in T if M.nth(e)]; c = [e for e in T if not M.nth(e)]; K = len(T); n = (6000, 3000)[len(f) > 1] // (1 if fine else 2)
    if not K: return 0.
    col = lambda e: cache.setdefault(e, (lambda v: v - v.mean())(M.ev(e, X, None)))
    if not f:
        Z = np.array([col(e) for e in c]).T; nz = np.linalg.norm(Z, axis=0); sv = np.linalg.svd(np.c_[np.ones(N) / N ** .5, Z / nz], compute_uv=False)
        if sv[-1] < 1e-5 * sv[0]: return -np.inf
        if top: return expout(Z, y, g, *(((401, 14.), (81, 13.), (31, 10.)) if fine else ((201, 11.), (49, 10.), (21, 8.)))[K - 1])
        r = yc - Z @ np.linalg.lstsq(Z, yc, rcond=None)[0]; return (N - 1 - K) / 2 * np.log1p(g) - (N - 1) / 2 * np.log1p(g * (r @ r) / (yc @ yc))
    assert not top and K <= 2; G = [cache.setdefault((e, n, scale), grid(e, X, n, scale)) for e in f]
    if K == 1: return float(logsumexp(linear(G[0][0], None, yc, N, g) + G[0][1]))
    if c: return float(logsumexp(linear(G[0][0], col(c[0])[None], yc, N, g)[:, 0] + G[0][1]))
    return float(logsumexp(linear(G[0][0], G[1][0], yc, N, g) + G[0][1][:, None] + G[1][1][None])) - log(2) * (f[0] == f[1])  # two equal terms: the prior's K! belongs to one of the 2 equal halves
def unit(T, X, y, n=4001):  # today's formula taken literally: the exact likelihood of an equation with ONE free constant c, integrated over the coefficients and c under the unit-information prior centred at the fit (data-dependent, not a proper prior in advance).  today - unit = error of Laplace alone
    m = M.Model(X, y); st = m.score(0, T); N, K, g = len(y), len(T), len(y); yc = y - y.mean(); th = st.v[1 + K]; cen = lambda F: F - F.mean(0)
    if not np.isfinite(st.lev): return np.nan
    D = lambda c: cen(m.design(T, np.array([c]))[:, 1:]); h = 1e-5 * (1 + abs(th)); F0 = D(th); J = np.c_[F0, (D(th + h) - D(th - h)) @ st.v[1:1 + K] / (2 * h)]; A = J.T @ J; r = yc - F0 @ st.v[1:1 + K]; S = r @ r + (yc @ yc - r @ r) / (1 + g); sd = np.sqrt(S / N * np.linalg.inv(A)[K, K]); d = np.linspace(-30 * sd, 30 * sd, n); l = np.full(n, -np.inf); nu = (N + K) / 2
    for i, x in enumerate(d):
        F = D(th + x)
        if not (np.isfinite(F).all() and np.abs(F).max() < 1e12): continue
        H = F.T @ F + A[:K, :K] / g; b = F.T @ yc - A[:K, K] * x / g; q = yc @ yc + A[K, K] * x * x / g - b @ np.linalg.solve(H, b); l[i] = -(nu - K / 2) * log(q) - np.linalg.slogdet(H)[1] / 2
    return logsumexp(l) + log(d[1] - d[0]) + K / 2 * log(pi) + lgamma(nu - K / 2) - lgamma(nu) + np.linalg.slogdet(A)[1] / 2 - (K + 1) / 2 * log(pi * g) + lgamma(nu) - lgamma((N - 1) / 2) + (N - 1) / 2 * log(yc @ yc)
def same(e):  # equal forms with a free constant: a minus sign outside, or under c * . , is absorbed; cos(x + c) is sin(x + c')
    if e[0] == "neg" and M.nth(e): return same(e[1])
    if e[0] in ("x", "1"): return e
    a = tuple(same(c) if isinstance(c, tuple) else c for c in e[1:])
    if e[0] == "sc" and len(e) == 2 and a[0][0] == "neg": a = (a[0][1],)
    return ("sin" if e[0] == "cos" and a[0][0] == "sh" else e[0], *a)
def space(X, y, kind, Kmax):
    T, P = terms(X, kind); out = []; exp = kind != "unary" and (y > 0).mean() > .5  # as in the package (infer.build); case 5: linear output only
    for K in range(Kmax + 1):
        for S in itertools.combinations_with_replacement(sorted(T, key=repr), K):
            if any(S.count(e) > 1 and not M.nth(e) for e in S): continue
            out.append((0, S)); K and exp and not any(map(M.nth, S)) and out.append((1, S))
    if kind == "const": out += [(0, S) for S in itertools.combinations(sorted((e for e in T if not M.nth(e)), key=repr), 3)]
    return out, T, P
def test():
    rng = np.random.default_rng(0); N = 30; X = rng.uniform(.5, 2, (N, 2)); C = {}
    y = 1 + .5 * X[:, 0] + .3 * rng.standard_normal(N); m = M.Model(X, y); s0 = m.score(0, []).lev; S = (("x", 0), ("x", 1)); assert abs(exact(0, S, X, y, 1, C) - (m.score(0, S).lev - s0)) < 1e-9; print("linear: equal to model.py")
    from scipy.integrate import nquad  # exp output, one column: a plain 3-dimensional integral over exp(a), b, log sigma
    y = np.exp(.2 + .5 * X[:, 0]) + .3 * rng.standard_normal(N); z = X[:, 0] - X[:, 0].mean(); zz = z @ z; yc = y - y.mean(); null = lgamma((N - 1) / 2) - LN2 - (N - 1) / 2 * log(yc @ yc / 2) + log(2 * pi / N) / 2
    def f(b, m, ls): s2 = np.exp(2 * ls); r = y - m * np.exp(z * b); return np.exp(-N * ls - (r @ r) / 2 / s2 + log(zz) / 2 + log(m) - ls - log(2 * pi * N) / 2 - m * m * b * b * zz / (2 * N * s2) - null)
    t = [np.linspace(-.1, 1.1, 90), np.linspace(1.6, 2.8, 90), np.linspace(-2.2, -.3, 70)]; v = sum(f(b, m, l) for b in t[0] for m in t[1] for l in t[2]) * np.prod([q[1] - q[0] for q in t]); a = [exact(1, (("x", 0),), X, y, q, {}) for q in (0, 1)]; print(f"exp output: {a[0]:.5f} {a[1]:.5f}, 3-dimensional sum {log(v):.5f}"); assert abs(a[1] - log(v)) < 2e-3 and abs(a[0] - a[1]) < 1e-3
    assert abs(np.exp(grid(("sin", ("sh", ("x", 0))), X * .05, 500, 5.)[1]).sum() - 1) < 1e-9; y = np.sin(2.3 * X[:, 0]) + .2 * rng.standard_normal(N); e = ("sin", ("sc", ("x", 0))); a = [exact(0, (e,), X, y, q, {}) for q in (0, 1)]; X2 = X * 1000; b = exact(0, (e,), X2, y, 1, {}); d = exact(0, (("ln", ("sh", ("x", 0))),), X, y, 1, {}) - exact(0, (("ln", ("sh", ("x", 0))),), X2, y, 1, {}); print(f"free constant: {a[0]:.5f} {a[1]:.5f}; metres to millimetres changes it by {b - a[1]:.1e} and {d:.1e}"); assert max(abs(b - a[1]), abs(d)) < 1e-6 and abs(a[0] - a[1]) < 1e-3
    y = np.exp(-.8 * X[:, 0]) + .02 * rng.standard_normal(N); c = np.linspace(-60, 60, 60001) / np.ptp(X[:, 0]); F = np.exp(c[:, None] * (X[:, 0] - X[:, 0].max())) * 1.; F = np.where(c[:, None] > 0, F, np.exp(c[:, None] * (X[:, 0] - X[:, 0].min()))); F = F - F.mean(1)[:, None]; u = SCALE / np.ptp(X[:, 0]); keep_ = np.abs(c) > 1e-6; v = logsumexp(linear(F[keep_], None, y - y.mean(), N, N) - np.log(pi * u * (1 + (c[keep_] / u) ** 2))) + log(c[1] - c[0]); a = exact(0, (("exp", ("sc", ("x", 0))),), X, y, 1, {}); print(f"exp(c x): {a:.4f}, direct sum over c {v:.4f}"); assert abs(a - v) < .02
def run(case, out):
    p, N, seed, _, kind, Kmax = CASES[case]; X, y = data(case); G, T, P = space(X, y, kind, Kmax); m = M.Model(X, y); s0 = m.score(0, []); t0 = time.time(); C = [{}, {}]
    lpr = np.array([m.lprior(*q) for q in G]); E = np.array([[exact(top, S, X, y, q, C[q]) for q in (0, 1)] for top, S in G]); te = time.time() - t0; t0 = time.time(); today = np.array([m.score(*q).lev for q in G]) - s0.lev; tt = time.time() - t0  # the fine grid counts
    lp = lpr + E[:, 1]; Z = logsumexp(lp); true = np.exp(lp - Z); lt = lpr + today; own = np.exp(lt - logsumexp(lt[np.isfinite(lt)])); big = true > 1e-4; both = np.isfinite(E).all(1); grid_ = np.abs(E[both & big, 0] - E[both & big, 1]).max(); d = (today - E[:, 1])[big & np.isfinite(today)]
    k = {(top, tuple(sorted(map(str, (key(e, P) for e in S))))): i for i, (top, S) in enumerate(G)}; assert len(k) == len(G)
    t0 = time.time(); f, _ = infer.fast(X, y, seed=0); F = f.finite(); tf = time.time() - t0; got = {}; outside = []; Zf = logsumexp([q.lp for q in F]); empty = float(sum(np.exp(q.lp - Zf) for q in F if q.top and not q.trees)); eq = lambda q: ("exp: " if q.top else "") + " + ".join(map(M.show, q.trees))
    for q in F:
        i = k.get((q.top * bool(q.trees), tuple(sorted(map(str, (key(same(e), P) for e in q.trees))))))
        if i is None: outside.append((q.lp, eq(q)))
        elif np.isfinite(E[i, 1]) and q.lp - s0.lev > got.get(i, (-np.inf,))[0]: got[i] = q.lp - s0.lev, q.lpr - lpr[i], q.lev - s0.lev - E[i, 1]
    I = np.array(sorted(got)); h, dear, ev_ = np.array([got[i] for i in I]).T; sh_ = true[I] > 1e-4; s = np.exp(h - logsumexp(h)); miss = 1 - true[I].sum(); b = int(I[np.argmax(h)]); eS = np.abs(h - lp[I])[true[I] > 1e-4].max(); lead = np.sort(h)[-1] - np.sort(h)[-2]; cert = bool(lead > 2 * eS and (1 - miss) * np.exp(-2 * eS) * s.max() > miss); show = lambda i: ("exp: " if G[i][0] else "") + " + ".join(map(M.show, G[i][1]))
    order = np.argsort(-s); err = h - lp[I]; B = {}
    for q in (.95, .99):  # the theorem on the subset A that holds a share q of the stated probability: P = (1 - m_A) s_A exp(-e_G) / sum, so only the spread of the errors matters
        A = order[:int(np.searchsorted(np.cumsum(s[order]), q)) + 1]; sA = s[A] / s[A].sum(); mA = 1 - true[I[A]].sum(); sp = float(np.ptp(err[A])); assert (true[I[A]] <= (1 - mA) * np.exp(sp) * sA + 1e-9).all() and (true[I[A]] >= (1 - mA) * np.exp(-sp) * sA - 1e-9).all(); assert np.allclose(true[I[A]], (1 - mA) * sA * np.exp(-err[A]) / (sA * np.exp(-err[A])).sum())
        l2 = np.sort(h[A])[-1] - np.sort(h[A])[-2] if len(A) > 1 else np.inf; B[str(q)] = dict(equations=len(A), mass_outside=float(mA), spread=sp, low=float((1 - mA) * np.exp(-sp) * sA[0]), high=float(min(1, (1 - mA) * np.exp(sp) * sA[0])), surely_best=bool(l2 > sp and (1 - mA) * np.exp(-sp) * sA[0] > mA))
    U = [(show(int(i)), float(true[i]), float(today[i] - E[i, 1]), float(today[i] - u), float(u - E[i, 1])) for i in np.argsort(-true) if true[i] > 1e-3 and not G[i][0] and sum(map(M.nth, G[i][1])) == 1 for u in [unit(G[i][1], X, y)]][:10]
    if case == 6: j = G.index((0, (("inv", ("sh", ("x", 0))),))); B["true form"] = dict(true=float(true[j]), today=float(own[j]), found=float(s[I == j][0]) if (I == j).any() else 0.)
    r = dict(case=case, graphs=len(G), terms=len(T), Z=Z, grid=grid_, e95=float(np.percentile(np.abs(d), 95)) if len(d) else 0., emax=float(np.abs(d).max()), missing=float(miss), found=len(I), found_outside=len(outside), outside_share=float(sum(np.exp(a - Zf) for a, _ in outside)), outside=[(b, float(np.exp(a - Zf))) for a, b in sorted(outside)[::-1][:6]], empty_twice=empty, bounds=B, split=U, best_true=show(int(np.argmax(true))), best_fast=show(b), same=bool(b == np.argmax(true)), stated=float(s.max()), true=float(true[b]), today_all=float(own[b]), e_found=float(eS), e_price=float(np.abs(dear[sh_]).max()), e_evidence=float(np.abs(ev_[sh_]).max()), e_best=float(ev_[np.argmax(h)]), today_fails=[(show(int(i)), float(true[i])) for i in np.flatnonzero(big & ~np.isfinite(today))][:6], certificate=cert,
             tv_today=float(np.abs(np.where(np.isfinite(own), own, 0) - true).sum() / 2), secs=[round(te), round(tt), round(tf)], top=[(show(int(i)), float(true[i]), float(own[i]), int(i) in got) for i in np.argsort(-true)[:12]])
    if kind == "const": r["scales"] = {str(c): [float(np.exp(q[b] - logsumexp(q))), show(int(np.argmax(q)))] for c in (1., 5., 25.) for q in [lpr + np.array([exact(top, S, X, y, 0, C[0], c) for top, S in G])]}
    print(json.dumps(r, indent=1, default=float)); open(f"{out}/case_{case}.json", "w").write(json.dumps(r, default=float))
if __name__ == "__main__": test() if sys.argv[1] == "test" else run(int(sys.argv[1]), sys.argv[2])
