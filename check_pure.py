"""Checks the theorems and the setting "adaptive" of notes/theory_pure.md (about 10 s); the derivation itself: check_path.py. few = today, unknown = adaptive, page = coefficients of adaptive. No benchmark data, nothing in model.py or infer.py is changed.  python check_pure.py"""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np; from math import lgamma, log, log2; from itertools import combinations; from scipy.special import logsumexp; from scipy.integrate import quad
import model as M, infer
L2 = log(2); lC = lambda n, k: lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1); R = np.array([.1, .3, 1, 3, 10, 30]); r = np.random.default_rng(0); near = lambda a, b, tol=1e-9: abs(a - b) <= tol * (1 + abs(b))
def few(p, k, m, bits=0.): K = k + m; return -(K + 1) * L2 - K * L2 + lC(K, k) - lC(p, k) + lgamma(m + 1) - bits * L2  # log prior: k plain, m formed terms with together `bits`
def unknown(p, k, m, bits=0.): K = k + m; return -log((K + 1) * (K + 2)) - log(K + 1) - lC(p, k) + lgamma(m + 1) - bits * L2
def ev_i(Z, y, tau):  # log evidence relative to "no terms", b ~ N(0, tau s2), Z standardised, y centred; row form, any K
    N = len(y); V = np.eye(N) + tau * Z @ Z.T; return -np.linalg.slogdet(V)[1] / 2 - (N - 1) / 2 * log(y @ np.linalg.solve(V, y) / (y @ y))
def ev_g(Z, y): N, K = Z.shape; e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; return (N - 1 - K) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * (e @ e) / (y @ y))
def ev(Z, y): return logsumexp([ev_i(Z, y, min(1, a / Z.shape[1])) for a in R]) - log(6)
def data(N, K, rho=0., noise=1.): X = r.normal(size=(N, K)) * (1 - rho) ** .5 + rho ** .5 * r.normal(size=(N, 1)); Z = (X - X.mean(0)) / X.std(0); y = Z @ r.normal(size=K) + noise * r.normal(size=N); return Z, y - y.mean()
# 1 the integrals over h and w
for K in range(6):
    assert near(quad(lambda h: (1 - h) * h ** K, 0, 1)[0], 1 / ((K + 1) * (K + 2)))
    for k in range(K + 1): assert near(quad(lambda w: np.exp(lC(K, k)) * w ** k * (1 - w) ** (K - k), 0, 1)[0], 1 / (K + 1))
# 2 the prior sums to at most 1 (p = 5, formed terms of 3, 4, 4, 5 bits)
p, q = 5, [3, 4, 4, 5]
for f in (few, unknown): t = sum(np.exp(f(p, k, m, sum(b))) * np.exp(lC(p, k)) for k in range(p + 1) for m in range(5) for b in combinations(q, m)); print(f"2 prior sum, {f.__name__}: {t:.3f}"); assert t <= 1
# 3 today's prior in model.py = few (h = w = 1/2), up to drawing the inputs with repetition: k! / p^k instead of 1 / C(p, k)
X = r.normal(size=(40, 100)) + 5; y = X[:, 0] + r.normal(size=40); m = M.Model(X, y); F = [("sin", ("x", 0)), ("mul", ("x", 1), ("x", 2)), ("ln", ("x", 3))]; big = 0
for k in range(8):
    for n in range(4):
        T = tuple(sorted([("x", j + 10) for j in range(k)] + F[:n], key=repr)); b = sum(M.bits([e], 100, m.P.W0, m.P) + log2(1 - m.P.W0) for e in F[:n])
        gap = lgamma(k + 1) - k * log(100) + lC(100, k); assert near(m.lprior(0, T), log(.8) + few(100, k, n, b) + gap); big = max(big, -gap)
print(f"3 drawing with repetition costs today {big:.2f} nats at 7 of 100 inputs; all 100: {-(lgamma(101) - 100 * log(100)) / L2:.0f} bits")
# 4 bits of page one
for f in (few, unknown): print("4", f.__name__, [round(-f(100, k, 0) / L2, 1) for k in (0, 1, 2, 3, 5, 10, 30, 100)])
print("4 unknown - few, bits, k plain and m formed:", {(k, n): round((few(100, k, n) - unknown(100, k, n)) / L2, 1) for k, n in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (0, 3), (5, 1), (10, 1))})
# 5 unknown without formed terms = class Linear, but for the factor 1 / (K + 1) of w and its normalisation (p + 2) / (p + 1)
l = infer.Linear(X[:, :9], y)
for k in range(10): assert near(float(l.size(np.int64(k))), unknown(9, k, 0) + log(k + 1) + log(11 / 10))
# 6 coefficients: equal to the g-prior for one term and for uncorrelated terms at tau = 1; class Linear's "all inputs" is the page's prior, also with p > N
for N in (20, 50):
    Z, v = data(N, 1); assert near(ev_i(Z, v, 1), ev_g(Z, v)); Q = np.linalg.qr(np.c_[np.ones(N), r.normal(size=(N, 5))])[0][:, 1:] * N ** .5; v = r.normal(size=N) + Q[:, 0]; v -= v.mean(); assert near(ev_i(Q, v, 1), ev_g(Q, v))
for N, K in ((30, 8), (30, 60)):
    Z, v = data(N, K); l = infer.Linear(Z, v); st = next(iter(l.cache.values())); d = lambda a: ev_i(Z, v, min(1, a * (N - 1) / (N * K))); assert near(st.lev - l.c0, logsumexp([d(a) for a in R]) - log(6), 1e-7)
for rho in (0, .5, .9):
    for K in (1, 2, 3, 5, 10):
        D = np.array([(ev(Z, v) - ev_g(Z, v), ev_i(Z, v, 1) - ev_g(Z, v)) for Z, v in (data(200, K, rho, s) for s in (.1, .3, 1, 3) for _ in range(25))]); print(f"6 correlation {rho}, K {K}: page - today, nats: 5%, median, 95% = {np.round(np.quantile(D[:, 0], (.05, .5, .95)), 1)};  tau = 1 alone {np.round(np.quantile(D[:, 1], (.05, .5, .95)), 1)}")
for K in (1, 2, 3, 5, 10, 30, 60): Z, v = data(50, K); assert K > 30 or ev(Z, v) >= ev_i(Z, v, 1) - log(6 / (R >= K).sum()) - 1e-9
# 7 more terms than rows: with K = N - 1 the g-prior's evidence is 1 for EVERY y; the page's prior still tells signal from noise
Z, _ = data(20, 19); assert all(abs(ev_g(Z, (u := r.normal(size=20)) - u.mean())) < 1e-6 for _ in range(5))
V = [ev(Z, (u := z + .3 * r.normal(size=20)) - u.mean()) for Z, _ in [data(20, 60) for _ in range(20)] for z in (Z[:, 0] * 3, 0)]; print(f"7 N 20, K 60, page's evidence: one strong input {np.mean(V[::2]):.1f}, pure noise {np.mean(V[1::2]):.1f} nats"); assert np.isfinite(V).all() and np.ptp(V) > .1
# 8 "unknown" is never dearer than "few" by more than a factor 9/4, for any equation
W = {(K, k): few(400, k, K - k) - unknown(400, k, K - k) for K in range(200) for k in range(K + 1)}; w = max(W, key=W.get); assert near(W[w], log(9 / 4)) and w == (2, 1); print(f"8 largest price of unknown over few: ln(9/4) = {W[w]:.2f} nats, at K, k = {w}")
# 9 closest answer on a scored set, and fast = exact + two errors, on random posteriors
for _ in range(2000):
    n, a = 30, r.integers(2, 29); lp = r.normal(size=n) * 3; P = np.exp(lp - logsumexp(lp)); S = P[:a]; m = 1 - S.sum(); q = r.dirichlet(np.ones(a)); kl = lambda q: float(np.sum(q * np.log(q / S)))
    assert near(kl(S / S.sum()), -log(1 - m), 1e-7) and kl(q) >= -log(1 - m) - 1e-12
    e = r.normal(size=a); s = S * np.exp(e); s /= s.sum(); E = np.abs(e).max(); assert np.allclose(P[:a], (1 - m) * s * np.exp(-e) / np.sum(s * np.exp(-e))) and ((1 - m) * np.exp(-2 * E) * s <= P[:a]).all() and (P[:a] <= (1 - m) * np.exp(2 * E) * s).all()
# 10 growing N: x1 + x2 true among all subsets of 5 correlated inputs, today's coefficients; few = today's shares at the top, unknown = adaptive
for N in (50, 500, 5000, 50000):
    out = {f.__name__: [] for f in (few, unknown)}
    for _ in range(10):
        Xn = r.normal(size=(N, 5)) + r.normal(size=(N, 1)); y = .3 * Xn[:, 0] + .3 * Xn[:, 1] + r.normal(size=N); Z = (Xn - Xn.mean(0)) / Xn.std(0); y -= y.mean(); C = Z.T @ Z; c = Z.T @ y; J = [c_ for k in range(6) for c_ in combinations(range(5), k)]
        rs = [y @ y - (c[list(j)] @ np.linalg.solve(C[np.ix_(j, j)], c[list(j)]) if j else 0) for j in J]; l = np.array([(N - 1 - len(j)) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * q / (y @ y)) for j, q in zip(J, rs)])
        if N == 50: assert near(l[-1], ev_g(Z, y), 1e-7)
        bic = np.array([-len(j) / 2 * log(N) - (N - 1) / 2 * log(q / (y @ y)) for j, q in zip(J, rs)]); assert np.abs(l - bic).max() < 5  # theorem 3: the O(1)
        for f in (few, unknown): v = l + [f(5, len(j), 0) for j in J]; out[f.__name__].append(np.exp(v[J.index((0, 1))] - logsumexp(v)))
    print("10 rows", N, "mean probability of the true inputs", {a: round(float(np.mean(b)), 3) for a, b in out.items()})
# 11 exp on top, noise level unknown: E exp(t) is infinite, cut at c it grows without limit; the median is exp(0) = 1
from scipy.stats import t as T
c = [quad(lambda u: np.exp(u + T.logpdf(u, 20)), -30, b, limit=500)[0] for b in (10, 40, 80, 160)]; assert all(b > a for a, b in zip(c, c[1:])) and c[-1] > 1e30; print("11 E exp(t), 20 degrees of freedom, cut at 10, 40, 80, 160:", ["%.3g" % v for v in c])
# 12 the price of one more separate term, bits saved by unknown
print("12 a further formed term, bits saved by unknown over few, K -> K + 1:", {K: round((unknown(50, 0, K + 1) - unknown(50, 0, K) - few(50, 0, K + 1) + few(50, 0, K)) / L2, 2) for K in (1, 2, 3, 10, 100)})
print("all asserts passed")
