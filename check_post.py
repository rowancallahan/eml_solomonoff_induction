"""post.py against integrals done without its formulas.   python check_post.py   (about 20 s)"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, model as M, post; from scipy.special import gammaln
rng = np.random.default_rng(0); N = 40; X = rng.uniform(.5, 2.5, (N, 2)); g = N; T = (("ln", ("x", 1)), ("x", 0))
def draws(y, Z, icept, n=400_000):  # posterior draws from the hierarchy itself: sigma^2 | y, then intercept and b | sigma, y from the joint normal of prior and likelihood with the coefficients' prior precision Zc'Zc / g
    A = np.c_[np.ones(N), Z] if icept else Z; Zc = Z - icept * Z.mean(0); L = np.zeros((A.shape[1],) * 2); L[icept:, icept:] = Zc.T @ Zc / g; H = A.T @ A + L; h = np.linalg.solve(H, A.T @ y); Q = y @ y - h @ H @ h; s2 = Q / 2 / rng.gamma((N - icept) / 2, size=n); return h + np.sqrt(s2)[:, None] * rng.standard_normal((n, len(h))) @ np.linalg.inv(np.linalg.cholesky(H))
for icept in (1, 0):
    Z = np.c_[np.log(X[:, 1]), X[:, 0]]; y = 2. * icept + Z @ [1.5, -.7] + .5 * rng.standard_normal(N); m = M.Model(X, y); st = m.score(0, T); st = M.State(0, st.trees, st.lev, st.lpr, st.v if icept else np.r_[0., np.linalg.lstsq(Z, y, rcond=None)[0]]); B = draws(y, Z, icept); Q, ex = post.intervals(m, st); assert ex and len(Q) == 2 + icept
    for i, (n, c, E) in enumerate(Q):
        for l in post.LEVELS: want = np.quantile(B[:, i], [(1 - l) / 2, (1 + l) / 2]); assert np.abs(want - E[l]).max() < .015 * (want[1] - want[0]), (n, l, want, E[l])
print("exact case: ends equal to 400,000 draws of the hierarchical model, with and without intercept")
# coverage where the model holds exactly: coefficients drawn from the g-prior, sigma = 1; any intercept
hit = {l: [] for l in post.LEVELS}
for _ in range(4000):
    Z = np.c_[np.log(X[:, 1]), X[:, 0]]; Zc = Z - Z.mean(0); b = np.sqrt(g) * np.linalg.inv(np.linalg.cholesky(Zc.T @ Zc)).T @ rng.standard_normal(2); y = 7 + Z @ b + rng.standard_normal(N); m = M.Model(X, y); st = m.score(0, T); Q, _ = post.intervals(m, st); [hit[l].append([E[l][0] < t < E[l][1] for (_, _, E), t in zip(Q, (7, *b))]) for l in post.LEVELS]
for l in post.LEVELS: h = np.mean(hit[l], 0); assert np.abs(h - l).max() < 3.5 * np.sqrt(l * (1 - l) / 4000), (l, h); print(f"model holds: {l:.0%} intervals cover {np.round(h, 3)} (intercept, two coefficients), 4,000 data sets")
# Laplace: a free constant, against the integral on a grid of (b, c) with the prior of the linearised model
for name, t, f, c0 in (("exp(c x)", ("exp", ("sc", ("x", 0))), lambda c: np.exp(c * X[:, 0]), .7), ("sin(c x)", ("sin", ("sc", ("x", 0))), lambda c: np.sin(c * X[:, 0]), 2.)):
    for snr in (2, 10):
        v = f(c0); y = v + v.std() / snr * rng.standard_normal(N); m = M.Model(X, y); st = m.score(0, (t,)); Q, ex = post.intervals(m, st); assert not ex; (_, at, sd_, nu), = post.given(m, st)[0]; J = post.jac(m, st)[0]; J = (J - J[:, :1] * (J.mean(0) / 1))[:, 1:]; A = J.T @ J; yc = y - y.mean(); sb, sc = sd_[1:]
        bs, cs = at[1] + np.linspace(-14, 14, 401) * sb, at[2] + np.linspace(-14, 14, 401) * sc; W = np.empty((401, 401)); fh = f(st.v[2]); 
        for i, c in enumerate(cs): u = f(c); u = u - u.mean(); d = c - st.v[2]; W[:, i] = -(N + 1) / 2 * np.log(((yc[:, None] - np.outer(u, bs)) ** 2).sum(0) + (A[0, 0] * bs ** 2 + 2 * A[0, 1] * bs * d + A[1, 1] * d * d) / g)
        W = np.exp(W - W.max()); W /= W.sum(); out = []
        for i, (P, xs) in ((1, (W.sum(1), bs)), (2, (W.sum(0), cs))): F = np.cumsum(P); lo, hi = Q[i][2][.95]; out.append(float(np.interp(hi, xs, F) - np.interp(lo, xs, F)))
        print(f"Laplace {name:9} snr {snr:2}: its 95% intervals hold {out[0]:.3f} (coefficient) and {out[1]:.3f} (constant) of the integrated posterior")
# fixed coefficients, falling noise: g = N gets too wide, sd^2 ~ (rss + explained / (1 + N)); a prior on g and the flat prior do not
K3 = ("N", "hyper", "flat"); print("fixed coefficients (1.5, -.7), 1,000 data sets per line: coverage of the 80% / 95% interval, mean width / classical width")
for r in (1., .3, .1, .03):
    h = []; Z = np.c_[np.log(X[:, 1]), X[:, 0]]; f = Z @ [1.5, -.7]
    for _ in range(1000): m = M.Model(X, 7 + f + r * f.std() * rng.standard_normal(N)); st = m.score(0, T); E = [post.intervals(m, st, q)[0][1][2] for q in K3]; h.append([[e[.8][0] < 1.5 < e[.8][1], e[.95][0] < 1.5 < e[.95][1], (e[.95][1] - e[.95][0]) / (E[2][.95][1] - E[2][.95][0])] for e in E])
    h = np.mean(h, 0); assert (abs(h[1:, 1] - .95) < 3.5 * np.sqrt(.95 * .05 / 1000)).all() and (abs(h[1:, 0] - .8) < 3.5 * np.sqrt(.16 / 1000)).all(); print(f"  noise {r:4} of the signal: " + "; ".join(f"{k} {a:.3f} / {b:.3f}, width {w:.2f}" for k, (a, b, w) in zip(K3, h)))
