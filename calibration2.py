"""Calibration where fast and exact differ: truths drawn from the prior RESTRICTED to one class, shares computed under the same restricted prior.   python calibration2.py c|d OUT k/n | report OUT*.jsonl | test
c: 200 data sets, equations with at least one free constant, linear output (seeds 7_200_000 + i).   d: 100 data sets, VISIBLE exp output (seeds 7_350_000 + i).   Both on the inputs of reference case 6 (1 input, 40 rows), at most 2 terms; sigma = 1.
Visible, fixed before any draw, by the shape and not by an answer: y = m exp(z) + noise, sd(z) about sigma / m under the g-prior, so the curvature m z^2 / 2 is about sigma^2 / (2 m); the level m is uniform on (.1 sigma, 2 sigma): curvature at least a quarter of the noise.
The prior m ~ U(.1 sigma, 2 sigma) given sigma, p(sigma) ~ 1 / sigma, keeps its form when y is rescaled, so shares are calibrated for any fixed sigma.  exact(d): sigma by formula (incomplete gamma), m and coefficients on grids.
Three shares, all inside the class: exact; today's score on every equation of the class; the fast answer's own equations of the class.  The conditioning means: these numbers hold for truths of this class, not for a user who does not know the class."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time, numpy as np, model as M, reference as R; from math import log, pi, lgamma; from scipy.special import logsumexp, gammainc, gammaincc; from scipy.optimize import minimize
LEVEL = (.1, 2.)
def marg(c, W, y, nm=41):  # rows of c: coefficients of the orthonormal terms W -> log of the integral over m and sigma, constants common to all equations left out
    N, K = W.shape; h = (N + K + 1) / 2; eta = c @ W.T; top = eta.max(1); E = np.exp(eta - top[:, None]); q = (c * c).sum(1) * np.exp(-2 * top) / N; ee = (E * E).sum(1); mh = E @ y / ee; r = y - mh[:, None] * E; r0 = (r * r).sum(1); A = ee + q; m0 = np.maximum(mh * ee / A, 0); s = np.sqrt((r0 + mh * mh * q * ee / A) / A / (2 * h - 1)); lo = np.maximum(m0 - 9 * s, 0); hi = m0 + 9 * s
    m = lo[:, None] + (hi - lo)[:, None] * (np.arange(nm) + .5) / nm; Q = r0[:, None] + ee[:, None] * (m - mh[:, None]) ** 2 + q[:, None] * m * m; lm = np.log(m) - top[:, None]  # Q from residuals: y can reach e^30
    z1, z0 = (np.exp(np.minimum(np.log(Q / 2) + 2 * log(v) - 2 * lm, 600)) for v in LEVEL[::-1]); p = np.where(z0 > h, gammaincc(h, z0) - gammaincc(h, z1), gammainc(h, z1) - gammainc(h, z0))
    with np.errstate(divide="ignore"): lp = np.where(p > 0, np.log(np.where(p > 0, p, 1)), np.where(z1 < h, h * np.log(z1) - lgamma(h + 1), -np.inf))
    return logsumexp(K * lm - h * np.log(Q) + lp, axis=1) + np.log((hi - lo) / nm) - top
def polar(K):  # points and log weights of a crude integral over the coefficients
    r = np.exp(np.linspace(log(.3), log(400), 40)); d = log(r[1] / r[0])
    if K == 1: return np.r_[r, -r][:, None], np.log(np.r_[r, r] * d)
    a = 2 * pi * (np.arange(36) + .5) / 36; return (r[:, None, None] * np.c_[np.cos(a), np.sin(a)]).reshape(-1, 2), np.repeat(np.log(r * r * d * 2 * pi / 36), 36)
PO = {K: polar(K) for K in (1, 2)}
def tie(N, K): h = (N + K + 1) / 2; return -K / 2 * log(2 * pi * N) + lgamma(h) + h * log(2)
def crude(W, y): K = W.shape[1]; l = marg(PO[K][0], W, y, 15); i = int(np.argmax(l + PO[K][1])); return tie(len(y), K) + logsumexp(l + PO[K][1]), PO[K][0][i]
def scale(c, W, y):  # curvature at c from the Jacobian: directions of one standard deviation
    e = np.exp(W @ c - (W @ c).max()); m = max(e @ y / (e @ e), 1e-300); u = m * e; J = u[:, None] * W; J = J - np.outer(u, u @ J) / (u @ u); r = y - u; v = r @ r / len(y); return np.linalg.inv(np.linalg.cholesky(J.T @ J / v + 1e-6 * np.eye(len(c)))).T
def fine(W, y, c0, n, w):  # grid of n points per axis, +- w sd around the maximum
    K = W.shape[1]; f = lambda c: float(marg(np.atleast_2d(c), W, y, 61)[0])
    for _ in range(3): S = scale(c0, W, y); c0 = c0 + S @ minimize(lambda t: -f(c0 + S @ t), np.zeros(K), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=400)).x
    S = scale(c0, W, y); g = lambda t: f(c0 + S @ t); I = np.eye(K) * .1; H = np.array([[-(g(a + b) - g(a - b) - g(b - a) + g(-a - b)) / .04 for a in I] for b in I]); ev, U = np.linalg.eigh(H); S = S @ (U / np.sqrt(np.maximum(ev, 1e-4))); t = np.linspace(-w, w, n); P = np.array(np.meshgrid(*[t] * K, indexing="ij")).reshape(K, -1).T
    return tie(len(y), K) + logsumexp(marg(c0 + P @ S.T, W, y, 41)) + K * log(t[1] - t[0]) + np.linalg.slogdet(S)[1]
def setup(mode):
    X, y0 = R.data(6); G, T, P = R.space(X, 1 + 0 * y0, "const", 2); G = [q for q in G if 1 <= len(q[1]) <= 2 and (not q[0] and any(map(M.nth, q[1])) if mode == "c" else q[0])]; C = {}; m0 = M.Model(X, y0); W = {}
    if mode == "d":
        for top, S in G: Z = np.array([M.ev(e, X, None) for e in S]).T; Z = Z - Z.mean(0); u, s, _ = np.linalg.svd(Z / np.linalg.norm(Z, axis=0), full_matrices=False); W[S] = u if s[-1] > 1e-5 * s[0] else None
        G = [q for q in G if W[q[1]] is not None]
    lpr = np.array([m0.lprior(*q) for q in G]); return X, G, P, lpr, W, C
def draw(mode, s, X, G, lpr, W):
    rng = np.random.default_rng((7_200_000 if mode == "c" else 7_350_000) + s); N = len(X); lo, hi = X.min(0), X.max(0); pr = np.exp(lpr - logsumexp(lpr))
    while True:
        i = int(rng.choice(len(G), p=pr)); top, S = G[i]
        if mode == "d": m = LEVEL[0] + (LEVEL[1] - LEVEL[0]) * rng.random(); eta = W[S] @ (np.sqrt(N) / m * rng.standard_normal(len(S))); f = m * np.exp(eta); break
        th = []
        for e in S:
            if M.nth(e): v = M.ev(e[1][1], X, None); t = R.SCALE * np.tan(pi * (rng.random() - .5)); th.append(t / np.ptp(v) if e[1][0] == "sc" else t * np.abs(v).mean())
        if not all(M.finite(e, lo, hi, th[sum(map(M.nth, S[:j])):]) for j, e in enumerate(S)): continue
        it = iter(th); F = np.array([M.ev(e, X, it) for e in S]).T; F = F / np.abs(F).max(0); Z = F - F.mean(0); f = np.sqrt(N) * np.linalg.svd(Z / np.linalg.norm(Z, axis=0), full_matrices=False)[0] @ rng.standard_normal(len(S)); break
    return i, f + rng.standard_normal(N), rng
def dense(S, X, y, n, C):  # one free constant: n points on the quantiles of its prior; cos(c x) at large c is a fine comb that few points miss
    f, c = [e for e in S if M.nth(e)], [e for e in S if not M.nth(e)]; assert len(f) == 1; F, w = C.setdefault((f[0], n), None) or C.__setitem__((f[0], n), R.grid(f[0], X, n, R.SCALE)) or C[f[0], n]; v = M.ev(c[0], X, None)[None] if c else None; l = R.linear(F, None if v is None else v - v.mean(), y - y.mean(), len(y), len(y)); return float(logsumexp((l if v is None else l[:, 0]) + w))
def exact(mode, X, y, G, W, C, lpr, fits=None):  # -> log evidence of every equation, largest change to a finer grid among the leaders
    if mode == "c": one = [sum(map(M.nth, S)) == 1 for _, S in G]; E = np.array([dense(q[1], X, y, 60000, C[0]) if a else R.exact(*q, X, y, 1, C[1]) for q, a in zip(G, one)]); near = np.argsort(-(lpr + E))[:6]; return E, max(abs(E[i] - (dense(G[i][1], X, y, 41000, C[0]) if one[i] else R.exact(*G[i], X, y, 0, C[1]))) for i in near)
    r = [crude(W[S], y) for _, S in G]; E = np.array([a for a, _ in r]); at = [c for _, c in r]
    for i, ((_, S), v) in enumerate(zip(G, fits)):  # second start: the least-squares fit; the crude sum can miss a sharp peak altogether
        if v is not None and np.isfinite(v).all():
            c = W[S].T @ (np.array([M.ev(e, X, None) for e in S]).T @ v[1:]); l = marg(c[None], W[S], y, 61)[0]
            if l > marg(at[i][None], W[S], y, 61)[0]: at[i] = c; E[i] = max(E[i], tie(len(y), len(S)) + l + np.linalg.slogdet(scale(c, W[S], y))[1] + len(S))
    near = np.flatnonzero(lpr + E > (lpr + E).max() - 15)
    for i in near: E[i] = fine(W[G[i][1]], y, at[i], *((201, 10.) if len(G[i][1]) == 1 else (41, 9.)))
    lead = near[np.argsort(-(lpr + E)[near])[:4]]; return E, max(abs(E[i] - fine(W[G[i][1]], y, at[i], *((601, 13.) if len(G[i][1]) == 1 else (81, 12.)))) for i in lead)
if __name__ == "__main__" and sys.argv[1] in ("c", "d"):
    import infer; mode = sys.argv[1]; k, n = map(int, sys.argv[3].split("/")); X, G, P, lpr, W, _ = setup(mode); C = [{}, {}]; o = open(f"{sys.argv[2]}_{mode}_{k}.jsonl", "w"); key = lambda top, S: (top, tuple(sorted(str(R.key(R.same(e), P)) for e in S))); ix = {key(*q): i for i, q in enumerate(G)}; assert len(ix) == len(G); sh = lambda l: np.exp(np.where(np.isfinite(l), l, -np.inf) - logsumexp(l[np.isfinite(l)]))
    for s in range(200 if mode == "c" else 100)[k::n]:
        i0, y, rng = draw(mode, s, X, G, lpr, W); t = time.time(); m = M.Model(X, y); fit = [m.score(*q) for q in G]; own = np.array([q.lev for q in fit]); E, err = exact(mode, X, y, G, W, C, lpr, [q.v for q in fit]); p = sh(lpr + E); w = sh(lpr + own); te = time.time() - t; f, _ = infer.fast(X, y, seed=0); F = f.finite(); b = max(F, key=lambda q: q.lp); h = np.full(len(G), -np.inf)
        for q in F:
            j = ix.get(key(q.top, q.trees)) if q.trees else None
            if j is not None: h[j] = max(h[j], q.lp)
        z = sh(h) if np.isfinite(h).any() else None; rank = lambda p: float(p[p > p[i0]].sum() + rng.random() * p[p == p[i0]].sum()); r = dict(seed=s, truth=" + ".join(map(M.show, G[i0][1])), u=rank(p), err=float(err), in_class=ix.get(key(b.top, b.trees)) is not None if b.trees else False, secs=round(te), missing=float(1 - p[np.isfinite(h)].sum()), scored=bool(np.isfinite(h[i0])), u_today=rank(w))
        for a, q in (("exact", p), ("today", w), ("fast", z)): j = int(np.argmax(q)) if q is not None else -1; r[a] = float(q[j]) if j >= 0 else None; r[a + "_hit"] = j == i0; r[a + "_true"] = float(p[j]) if j >= 0 else None
        print(json.dumps(r), file=o, flush=True)
elif __name__ == "__main__" and sys.argv[1] == "test":  # d: exact against a plain sum over m, log sigma and one coefficient; draws scale with sigma
    X, G, P, lpr, W, C = setup("d"); y = 1.2 * np.exp(.6 * (X[:, 0] - 1.5)) + np.random.default_rng(5).standard_normal(len(X)); w = W[next(S for _, S in G if len(S) == 1 and S[0] == ("x", 0))]; N = len(y); a, c0 = crude(w, y); q = [fine(w, y, c0, *g) for g in ((201, 10.), (601, 13.))]; c = np.linspace(-150, 150, 3001); ls = np.linspace(-3, 6, 181); tot = []
    for l in ls: sg = np.exp(l); m = sg * (LEVEL[0] + (LEVEL[1] - LEVEL[0]) * (np.arange(400) + .5) / 400); e = np.exp(np.minimum(c[:, None] * w[:, 0], 300)); Q = y @ y - 2 * m * (e @ y)[:, None] + m * m * ((e * e).sum(1) + c * c / N)[:, None]; tot.append(logsumexp(-(N + 1) * l - Q / 2 / sg ** 2 + np.log(m)) + log(m[1] - m[0])   )  # d sigma / sigma, 1 / (M sigma) dm, sigma^-(N + K)
    v = logsumexp(np.array(tot) - ls) + log(ls[1] - ls[0]) + log(c[1] - c[0]) - log(2 * pi * N) / 2 + log(2); print(f"exp output: crude {a:.3f}, grids {q[0]:.4f} {q[1]:.4f}, plain 3-dimensional sum {v:.4f}"); assert abs(q[1] - v) < .02
elif __name__ == "__main__":
    from scipy.stats import kstest
    for mode in "cd":
        Q = [json.loads(l) for f in sys.argv[2:] if f"_{mode}_" in f for l in open(f)]
        if not Q: continue
        n = len(Q); print(f"## {mode}: {n} data sets; largest grid change {max(q['err'] for q in Q):.3f} nats; the fast answer is in the class {np.mean([q['in_class'] for q in Q]):.2f}; truth scored by the search {np.mean([q['scored'] for q in Q]):.2f}; exact probability never scored {np.mean([q['missing'] for q in Q]):.2f}\n| shares in the class | sets | stated | right | difference (error) | exact share of that equation | within .05 or 2.6 errors | rank uniform, KS p |\n|" + "---|" * 8)
        for a in ("exact", "today", "fast"):
            V = [q for q in Q if q[a] is not None]; b, h = np.array([q[a] for q in V]), np.array([q[a + "_hit"] for q in V], float); e = np.sqrt((b * (1 - b)).sum()) / len(V); d = b.mean() - h.mean(); ks = {"exact": "u", "today": "u_today"}.get(a); print(f"| {a} | {len(V)} | {b.mean():.3f} | {h.mean():.3f} | {d:+.3f} ({e:.3f}) | {np.mean([q[a + '_true'] for q in V]):.3f} | {'yes' if abs(d) <= max(.05, 2.6 * e) else 'NO'} | {kstest([q[ks] for q in V], 'uniform').pvalue:.3f} |" if ks else f"| {a} | {len(V)} | {b.mean():.3f} | {h.mean():.3f} | {d:+.3f} ({e:.3f}) | {np.mean([q[a + '_true'] for q in V]):.3f} | {'yes' if abs(d) <= max(.05, 2.6 * e) else 'NO'} | - |")
