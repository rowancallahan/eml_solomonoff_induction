"""One equation plus a background:   y = a + sum_k b_k term_k + sum over ALL inputs u_j z_j + noise,   z_j: standardised input, u_j ~ N(0, s^2 t / p).
The u are integrated out: y ~ N(a + F b, s^2 V), V = 1 + (t / p) Z Z'.  With H = V^(-1/2), H y and H F follow today's model exactly (H leaves the constant alone, because the z_j have mean 0), so
    log p(y | G, t) = today's evidence of (H y, H F) - 1/2 log|V|.         Prior: t = 0 with 1 - background, else uniform on model.BGRID; scores are relative to t = 0, whose scores are today's.
fit1(X, y, ..): 1. t from a quick forward selection over simple terms, 2. today's search on the whitened data, 3. the best equations found scored again at every t: posterior over (equation, t) among those scored.
Needs the prior on g (g="hyper").  With g = N the evidence hardly rewards a fit better than 1 / N of the variance, and a background that shrinks the signal in V looks useful where there is none.
Only normal noise with linear output: behind exp the background would not be linear, and ln y noise with linear output has unequal weights.  Such equations compete at t = 0."""
import time, numpy as np, model as M, infer; from math import log, lgamma; from types import SimpleNamespace as NS; from scipy.special import logsumexp
class Background:
    def __init__(s, X, share):
        sd = X.std(0); s.ok = sd > 0; s.mu, s.sd = X.mean(0), np.where(s.ok, sd, 1.); s.Z = (X - s.mu) / s.sd / np.sqrt(s.ok.sum()); l, s.U = np.linalg.eigh(s.Z @ s.Z.T); s.l = np.maximum(l, 0); s.odds = log(share / (1 - share) / len(M.BGRID))
    def H(s, t): return (s.U / np.sqrt(1 + t * s.l)) @ s.U.T
    def cost(s, t): return s.odds - np.log1p(t * s.l).sum() / 2 if t else 0.  # log prior odds of t against 0, and |V|
    def effects(s, t, r): return t * s.Z.T @ (s.U @ ((s.U.T @ r) / (1 + t * s.l)))  # posterior mean of the background coefficients given the residual of the equation (columns Z)
    def whiten(s, m, t, look):  # makes m the model at t; look: y without the background of a first guess, for starts and proposals only
        assert m.noise == "normal" and not m.cache; m.y0, m.t = m.y, t
        if t: m.H = s.H(t); c = m.zz; m.y = m.z = m.y0 @ m.H; z = m.z - m.z.mean(); m.zz = z @ z; m.big = 1e3 * np.sqrt(m.zz); m.c0 += s.cost(t) - (m.N - 1) / 2 * log(m.zz / c); m.yl = m.zl = look; m.exp = False
def simple(X, y, most=30):  # plain inputs, and unary terms and products of the inputs most correlated with y -> columns, prices
    m = M.Model(X, y); p = X.shape[1]; z = y - y.mean(); C = X - X.mean(0); J = np.argsort(-np.abs(C.T @ z) / (np.linalg.norm(C, axis=0) + 1e-300))[:most]; lo, hi = X.min(0), X.max(0); E = [("x", j) for j in range(p)] + [(u, ("x", int(j))) for u in M.U if u != "neg" for j in J] + [M.canon(("mul", ("x", int(a)), ("x", int(b)))) for i, a in enumerate(J) for b in J[:i]]
    E = [e for e in E if M.box(e, lo, hi, None) is not None]; F = np.array([M.ev(e, X, None) for e in E]); F = F - F.mean(1)[:, None]; n = np.linalg.norm(F, axis=1); k = np.isfinite(n) & (n > 1e-9); return F[k] / n[k][:, None], np.array([M.bits([e], p, m.w, m.P) for e, a in zip(E, k) if a]) + m.P.root
def first(X, y, B, steps=25):  # -> t, and y without its background
    F, price = simple(X, y); N = len(y); z = y - y.mean(); best = (-np.inf,)
    for t in (0., *M.BGRID):
        H = B.H(t) if t else None; A, r = (F @ H, z @ H) if t else (F.copy(), z.copy()); zz = r @ r; n0 = (A * A).sum(1); S, top, base = [], 0., B.cost(t) - (N - 1) / 2 * log(zz / (z @ z)); keep = []; pay = 0.
        for K in range(1, min(steps, N // 3) + 1):
            d = (A * A).sum(1); g = np.where(d > 1e-7 * n0, (A @ r) ** 2 / np.maximum(d, 1e-300), 0); i = int(np.argmax(-(N - 1 - K) / 2 * np.log(np.maximum(r @ r - g, 1e-12 * zz)) - M.LN2 * price)); q = A[i] / np.sqrt(d[i]); r = r - q * (q @ r); A = A - np.outer(A @ q, q); S.append(i); pay += price[i]
            s = M.hyper(N, N - 1, K, max(r @ r / zz, 1e-15))[2] + lgamma(K + 1) - M.LN2 * pay
            if s > top: top, keep = s, S[:]
            if s < top - 10: break
        if base + top > best[0]: best = base + top, t, keep, H
    _, t, S, H = best; f = np.linalg.lstsq((F[S] @ H).T if t else F[S].T, z @ H if t else z, rcond=None)[0] @ F[S] if S else 0 * z; return t, y - B.Z @ B.effects(t, z - f) if t else y
def fit1(X, y, noise="normal", budget=M.INF, prior={}, top=100, **kw):  # as bench_unified.fit1; more: t, background (coefficients on X), share (its part of the variance of the fitted values), shares of t
    import bench_unified as U; P_ = M.Prior(**prior); share = P_.background; assert noise == "normal" and 0 < share < 1 and P_.g == "hyper"; t0 = time.time(); B = Background(X, share); t, look = first(X, y, B); left = budget - (time.time() - t0); late = .04 * budget if budget < M.INF else 0.
    r = U.fit1(X, y, noise, budget=left - late, prior=prior, back=lambda m: B.whiten(m, t, look), **kw); m = r["m"]; pre = time.time(); end = pre + max(late, 2.) if budget < M.INF else M.INF
    C = sorted(m.finite(), key=lambda q: -q.lp)[:top]; C = [q for q in C if not q.top] + [q for q in (m.state(0, []),) if q not in C]; R = [(q, t, m) for q in m.finite()]
    for a in (0., *M.BGRID):
        if a == t: continue
        n = infer.Model(X, y, noise, prior=prior); B.whiten(n, a, look); n.rep, n.t_end, n.budget = m.rep, end, 0.; n.Pf = getattr(m, "Pf", None)
        for q in C:
            if time.time() > end and a: break
            l, v, _ = n.fit(0, q.trees, q.v[1 + len(q.trees):])
            if np.isfinite(l): x = M.State(0, q.trees, l, q.lpr, v); n.cache[0, q.trees] = x; R.append((x, a, n))
    lp = np.array([q.lp for q, _, _ in R]); q, t1, n = R[int(np.argmax(lp))]; Z = logsumexp(lp)
    if t1 != t: n.t_end, n.budget = end, .02 * budget if budget < M.INF else 0.; st0 = q; st = n.icept(q)
    else: st0, st = r["st0"], r["st"]
    u = B.effects(t1, n.y0 - U.pred(st, X)) if t1 else np.zeros(X.shape[1]); f, b = U.pred(st, X), B.Z @ u; return r | dict(m=n, st=st, st0=st0, logZ=float(Z), t=t1, t_search=t, background=u * B.ok / B.sd / np.sqrt(B.ok.sum()), mu=B.mu, share=float(b.var() / (f + b).var()) if t1 else 0., shares={a: float(np.exp(logsumexp([x for x, z in zip(lp, R) if z[1] == a]) - Z)) for a in (0., *M.BGRID)}, secs=time.time() - t0)
def predict(r, X): import bench_unified as U; return U.pred(r["st"], X) + (X - r["mu"]) @ r["background"]
def test():
    rng = np.random.default_rng(0); N, p = 40, 6; X = rng.normal(2, 1, (N, p)); y = X[:, 0] + rng.standard_normal(N); B = Background(X, .5); t = 3.; T = [("x", 0), ("sq", ("x", 1))]; a = infer.Model(X, y); s = a.score(0, T); m = infer.Model(X, y); B.whiten(m, t, y); x = m.score(0, T)
    F = np.array([M.ev(e, X, None) for e in x.trees]).T; V = np.eye(N) + t * B.Z @ B.Z.T; Vi = np.linalg.inv(V); o = np.ones(N); P = Vi - np.outer(Vi @ o, Vi @ o) / (o @ Vi @ o); G = F.T @ P @ F; S = y @ P @ y - N / (N + 1) * (y @ P @ F) @ np.linalg.solve(G, F.T @ P @ y)  # from the definition: GLS, g-prior g = N, flat intercept, 1 / sigma
    l = lgamma((N - 1) / 2) - log(np.pi) * (N - 1) / 2 - np.linalg.slogdet(V)[1] / 2 - log(o @ Vi @ o) / 2 - log(1 + N) - (N - 1) / 2 * log(S); print("evidence with background, code and definition:", x.lev - B.odds, l); assert abs(x.lev - B.odds - l) < 1e-8
    h = np.linalg.lstsq(np.c_[o, F].T @ Vi @ np.c_[o, F], np.c_[o, F].T @ Vi @ y, rcond=None)[0]; assert np.allclose(h, x.v); r = y - np.c_[o, F] @ h; assert np.allclose(B.effects(t, r), t * B.Z.T @ Vi @ r); print("coefficients and background: equal to generalised least squares")
if __name__ == "__main__": test()
