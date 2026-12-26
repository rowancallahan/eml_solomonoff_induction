"""Accurate evidence of an equation with exp output or free constants, beside today's formula (Laplace).  accurate(m, st, prior) -> (log evidence, its error in nats)       python evidence.py test
prior "unit": the likelihood in full, the prior that today's formula implies: quadratic, |J (v - v^) + f|^2 / g, J the Jacobian at the fit without its intercept part, f the fitted signal (norm^2 tss - rss).  It depends on the fit, so it is not a prior in advance; if the equation were linear in all its numbers the result would equal today's score exactly.
prior = a number: every free constant has a Cauchy density of that scale, in units of 1 / range (c * t) or mean size (c + t) of what it acts on; the coefficients the g-prior given the constants (linear output) or the quadratic prior above without the constants (exp output).
Intercept (exp output: exp(a)), linear coefficients and sigma are integrated by formula, the rest (exp output: coefficients and constants; linear: constants) by importance sampling: t with 4 degrees of freedom around the fit, a part of it 3 times as wide, and for the Cauchy prior a part drawn from the prior itself."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np, model as M, post; from math import lgamma, log, pi; from scipy.special import logsumexp
def units(e, X, th):  # natural unit of every free constant of a tree, at the fitted inner constants; order of model.ev
    if e[0] in ("x", "1"): return []
    t = list(th); own = M.free(e) if e[0] in ("sc", "sh") else False; rest, out = t[own:], []
    if own: v = M.ev(e[1], X, iter(rest)); out = [1 / np.ptp(v) if e[0] == "sc" else np.abs(v).mean()]
    for c in M.kids(e): n = M.nth(c); out += units(c, X, rest[:n]); rest = rest[n:]
    return out
def twins(e, root=True):  # equal functions at other constants, per free constant: "sign": sin(c t) at -c; pi, 2 pi: period of c in sin(c + t); None      (sin as a root: its coefficient takes the minus sign)
    if e[0] in ("x", "1"): return []
    out = [None] if e[0] in ("sc", "sh") and M.free(e) else []
    if e[0] in ("sin", "cos") and M.free(e[1]): return ["sign" if e[1][0] == "sc" and (root or e[0] == "cos") else None if e[1][0] == "sc" else pi if root else 2 * pi] + twins(e[1][1], False)
    for c in M.kids(e): out += twins(c, False)
    return out
class Integrand:
    def __init__(s, m, st, prior):
        K, L = len(st.trees), 1 + len(st.trees); s.lin = (m.noise, st.top) in (("normal", 0), ("lognormal", 1)); assert s.lin or (m.noise, st.top) == ("normal", 1), "Poisson, and linear output with lognormal noise: not covered"
        l = st.lev; v = np.array(st.v, float); J, r = post.jac(m, st); size = np.linalg.norm(m.design(st.trees, v[L:])[:, 1:], axis=0); J[:, 1:L] /= size; v[1:L] *= size; assert np.isfinite(J).all(); s.size = size  # terms scaled to length 1: exp(4.5 x) can exceed 1e12
        s.v, s.K, s.n, s.g, s.N, s.trees, s.X, s.prior = v, K, len(v) - L, m.N, m.N, st.trees, m.X, prior; s.y = m.z; s.lev = l
        q = J[:, 0] / np.linalg.norm(J[:, 0]); J = (J - np.outer(q, q @ J))[:, 1:]; s.rss, s.tss = r @ r, m.zz; f = J[:, :K] @ v[1:L]; f = f * np.sqrt((s.tss - s.rss) / (f @ f)) if not s.lin else f
        s.Jb, s.Jc, s.f = J[:, :K], J[:, K:], f; s.yy = m.zz if s.lin else s.y @ s.y; s.S = s.rss + (s.tss - s.rss) / (1 + s.g); s.D = s.n + K * (not s.lin); g1 = 1 + 1 / s.g; s.mu = np.exp(m.design(st.trees, v[L:]) @ st.v[:L]) if not s.lin else None
        if s.lin: Q = np.linalg.qr(s.Jb)[0]; R = s.Jc - Q @ (Q.T @ s.Jc); s.M = g1 * R.T @ R; s.d0 = np.zeros(s.n); s.h0 = np.linalg.slogdet(g1 * s.Jb.T @ s.Jb)[1]
        else: s.M = g1 * J.T @ J; s.d0 = -np.linalg.solve(J.T @ J, J.T @ f) / (1 + s.g); s.h0 = log(s.mu @ s.mu)
        s.unit = np.array([a for e, th in M.State(st.top, st.trees, 0, 0, v).items() for a in units(e, m.X, th)]) * (prior if prior != "unit" else 1)
        s.twin = [q if prior != "unit" else None for e in st.trees for q in twins(e)]; assert len(s.twin) == s.n
        k = s.D if prior == "unit" else s.D - s.n; Mk = s.M if prior == "unit" else s.M[:k, :k]  # dimensions with the quadratic prior: their linearised integral ties the scale to today's formula
        s.base = (l if prior == "unit" else m.lev(s.rss, K)) - ((lgamma((s.N - 1) / 2) - lgamma((s.N - 1 + k) / 2) + k / 2 * log(pi) - (s.N - 1) / 2 * log(s.S) - (np.linalg.slogdet(Mk)[1] if k else 0) / 2 - s.h0 / 2)); s.nu = s.N - 1 + k
    def __call__(s, U):  # rows of U: (coefficients), constants, as distances from the fit -> log integrand
        out = []
        with np.errstate(all="ignore"):
            for a in range(0, len(U), max(1, 2 ** 21 // (s.N * max(s.K, 1)))): out.append(s.some(U[a:a + max(1, 2 ** 21 // (s.N * max(s.K, 1)))]))
        l = np.concatenate(out); return np.where(np.isnan(l), -np.inf, l)
    def some(s, U):
        c = U[:, s.D - s.n:]; it = iter((s.v[1 + s.K:] + c).T[:, :, None]); F = np.stack([np.broadcast_to(M.ev(e, s.X, it), (len(U), s.N)) / a for e, a in zip(s.trees, s.size)], 2); ok = np.isfinite(F).all((1, 2)) & (np.abs(F).max((1, 2)) < 1e100); F = np.where(ok[:, None, None], F, 0.); pr = s.cauchy(c)
        if s.lin:
            F = F - F.mean(1, keepdims=True); yc = s.y - s.y.mean(); A = F.transpose(0, 2, 1) @ F; b = yc @ F
            if s.prior == "unit": H = A + s.Jb.T @ s.Jb / s.g; t = c @ s.Jc.T; b = b - t @ s.Jb / s.g; q0 = s.yy + (t * t).sum(1) / s.g
            else: H = A * (1 + 1 / s.g); q0 = s.yy
            H = np.where(ok[:, None, None], H, np.eye(s.K)); sg, ld = np.linalg.slogdet(H); ok &= sg > 0; H = np.where(ok[:, None, None], H, np.eye(s.K)); Q = q0 - (b * np.linalg.solve(H, b[:, :, None])[:, :, 0]).sum(1)
            if s.prior != "unit": ld = np.linalg.slogdet(s.Jb.T @ s.Jb)[1] + s.K * log(1 + 1 / s.g)  # the g-prior at these constants cancels |F'F|
        else:
            e = np.exp(s.v[0] + (F @ (s.v[1:1 + s.K] + U[:, :s.K])[:, :, None])[:, :, 0]); J = s.Jb if s.prior != "unit" else np.c_[s.Jb, s.Jc]; t = U[:, :J.shape[1]] @ J.T + s.f; ee = (e * e).sum(1); Q = s.yy - np.maximum(e @ s.y, 0) ** 2 / ee + (t * t).sum(1) / s.g; ld = np.log(ee); ok &= np.isfinite(ee)
        return np.where(ok, -s.nu / 2 * np.log(np.maximum(Q, 1e-300)) - ld / 2 + pr, -np.inf)
    def cauchy(s, c):  # log prior density of the constants, equal functions counted at one place: the half line or the period around the fit
        l = np.zeros(len(c))
        if s.prior == "unit": return l
        for i, (q, u) in enumerate(zip(s.twin, s.unit)):
            a = s.v[1 + s.K + i]; t = a + c[:, i]
            if isinstance(q, float): r = min(2 * pi * u / q, 300.); l += np.where(np.abs(c[:, i]) <= q / 2, np.log(np.sinh(r) / (np.cosh(r) - np.cos(2 * pi * t / q)) / q), -np.inf)
            else: l += -np.log(pi * u) - np.log1p((t / u) ** 2) + (np.where(t * a > 0, log(2), -np.inf) if q else 0.)
        return l
def accurate(m, st, prior="unit", n=2000, seed=0, tol=.1, most=32000):
    I = Integrand(m, st, prior); rng = np.random.default_rng(seed); D = I.D; assert D; ev, V = np.linalg.eigh(I.M / np.sqrt(np.outer(np.diag(I.M), np.diag(I.M)))); T = (V / np.sqrt(ev)) / np.sqrt(np.diag(I.M))[:, None] * np.sqrt(I.S / (I.N - 1)); Ti = np.linalg.inv(T); ld = np.linalg.slogdet(T)[1]
    part = [(.7, 1.), (.3, 3.)] if prior == "unit" else [(.5, 1.), (.2, 3.), (.3, None)]; nc = I.n
    td = lambda z, k, h: lgamma((4 + k) / 2) - lgamma(2) - k / 2 * log(4 * pi) - k * log(h) - (4 + k) / 2 * np.log1p((z * z).sum(1) / h ** 2 / 4)
    if prior != "unit" and nc: Tb = T @ T.T; kb = D - nc; C = np.linalg.cholesky(Tb[:kb, :kb]) if kb else None  # prior part: constants from the Cauchy density, coefficients from the t around the fit
    if not nc: part = part[:2] if prior == "unit" else [(.7, 1.), (.3, 3.)]
    out = []
    while True:
        U = []
        for a, h in part:
            k = int(round(a * n)); w = np.sqrt(4 / rng.chisquare(4, k))[:, None]
            if h: U.append(I.d0 + h * w * rng.standard_normal((k, D)) @ T.T)
            else: U.append(np.c_[(I.d0[:kb] + w * rng.standard_normal((k, kb)) @ C.T) if kb else np.zeros((k, 0)), I.unit * np.tan(pi * (rng.random((k, nc)) - .5)) - I.v[1 + I.K:]])
        U = np.concatenate(U); z = (U - I.d0) @ Ti.T; q = [np.log(a) + td(z, D, h) - ld for a, h in part if h]
        if part[-1][1] is None:
            c = (I.v[1 + I.K:] + U[:, D - nc:]) / I.unit; p = -(np.log(pi * I.unit) + np.log1p(c * c)).sum(1)
            if kb: p = p + td(np.linalg.solve(C, (U[:, :kb] - I.d0[:kb]).T).T, kb, 1.) - np.log(np.diag(C)).sum()
            q.append(np.log(part[-1][0]) + p)
        out.append(I(U) - logsumexp(q, 0)); l = np.concatenate(out); w = np.exp(l - l.max()); err = w.std() / w.mean() / np.sqrt(len(w))
        if 2 * err < tol / 2 or len(l) >= most: return I.base + l.max() + log(w.mean()), 2 * err
        n = 3 * len(l)
def grid(m, st, prior, half, n):  # slow check: a full grid in the directions of the fit, D <= 3
    I = Integrand(m, st, prior); L = np.linalg.cholesky(np.linalg.inv(I.M) * I.S / (I.N - 1)); t = np.linspace(-half, half, n); Z = np.array(np.meshgrid(*[t] * I.D, indexing="ij")).reshape(I.D, -1).T; return I.base + logsumexp(I(I.d0 + Z @ L.T)) + I.D * log(t[1] - t[0]) + np.linalg.slogdet(L)[1]
if __name__ == "__main__":
    import reference as R; rng = np.random.default_rng(1); x, sc, sh = ("x", 0), (lambda e: ("sc", e)), (lambda e: ("sh", e)); bad = 0
    for N in (40, 200):
        X = rng.uniform(.5, 3, (N, 3)); e = rng.standard_normal(N)
        for name, y, top, T, ref in (("sin(c x)", np.sin(2.3 * X[:, 0]) + .2 * e, 0, [("sin", sc(x))], 1), ("sin(c x) + x2", np.sin(2.3 * X[:, 0]) + X[:, 1] + .3 * e, 0, [("sin", sc(x)), ("x", 1)], 1), ("ln(x + c)", np.log(X[:, 0] + .3) + .1 * e, 0, [("ln", sh(x))], 1), ("1/(x + c) + x2", 1 / (X[:, 0] + 1.5) + .2 * X[:, 1] + .03 * e, 0, [("inv", sh(x)), ("x", 1)], 1), ("exp(c x)", np.exp(-.8 * X[:, 0]) + .05 * e, 0, [("exp", sc(x))], 1),
                                    ("sin(c x) + exp(c x2)", np.sin(2.3 * X[:, 0]) + np.exp(.7 * X[:, 1]) + .2 * e, 0, [("sin", sc(x)), ("exp", sc(("x", 1)))], 2), ("exp: x1", np.exp(.5 * X[:, 0]) + .3 * e, 1, [x], 0), ("exp: x1 + x2", np.exp(.5 * X[:, 0] - .4 * X[:, 1]) + .1 * e, 1, [x, ("x", 1)], 0), ("exp: x1 + x2 + x3", np.exp(.5 * X[:, 0] - .4 * X[:, 1] + .3 * X[:, 2]) + .3 * e, 1, [x, ("x", 1), ("x", 2)], 0), ("exp: sin(c x)", np.exp(np.sin(2.3 * X[:, 0])) + .1 * e, 1, [("sin", sc(x))], 0)):
            m = M.Model(X, y); st = m.score(top, T); nul = m.score(0, []).lev; D = len(st.v) - 1 - (0 if top else len(T))
            for prior in ("unit", 5.):
                a, er = accurate(m, st, prior); G = [grid(m, st, prior, h, k) for h, k in (((30, 6001), (40, 12001)) if D == 1 else ((14, 281), (18, 451)) if D == 2 else ((9, 61), (11, 81)))]; line = f"N {N} {name}, prior {prior}: sampled {a - st.lev:+.3f} (error {er:.3f}), grid {G[1] - st.lev:+.3f} (two grids differ by {abs(G[0] - G[1]):.1e})"; d = [a - G[1]]
                if ref and prior != "unit": q = R.exact(0, tuple(st.trees), X, y, 1, {}); d.append(a - nul - q); line += f", reference.py {q + nul - st.lev:+.3f}"
                if ref == 1 and prior == "unit": q = R.unit(st.trees, X, y); d.append(a - nul - q); line += f", reference.py {q + nul - st.lev:+.3f}"
                f = bool(max(map(abs, d)) > .1); bad += f; print(line + "  <-- OFF" * f, flush=True)
    print("cases off by more than .1 nats:", bad); assert not bad
