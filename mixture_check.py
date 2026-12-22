"""Preference of core-linear's linear part for a linear equation against the same equation as a graph, in bits. usage: python mixture_check.py CODEDIR (graph_eml.py, linear.py of core-linear ee94280)
f(g) = (N - 1 - k) / 2 log(1 + g) - (N - 1) / 2 log(1 + g q), q = 1 - R2 (orthogonal columns): graph f(N), linear part log mean over tau of exp f(N tau). For N >> s / k this tends to log mean exp((1 - 1 / tau) s / 2 - k / 2 log tau). Expected q = (1 - k / (N - 1)) / (1 + s), s = var(signal) / var(noise)."""
import sys; sys.path.insert(0, sys.argv[1]); import numpy as np, graph_eml as G, linear as L
T = L.TAU
def pref(N, k, q): f = lambda g: (N - 1 - k) / 2 * np.log1p(g) - (N - 1) / 2 * np.log1p(g * q); return (L.logsumexp(f(N * T)) - np.log(len(T)) - f(N)) / np.log(2)
qe = lambda N, k, s: (1 - k / (N - 1)) / (1 + s)
if __name__ == "__main__":
    w = []; print("formula against the code (one draw each, R2 of that draw):")
    for N, k, s in ((50, 1, 1), (100, 3, 4), (100, 3, 100), (300, 10, 25), (1000, 3, 2500), (1000, 20, 5), (200, 1, 1e4)):
        r = np.random.default_rng([N, k]); p = max(k, 25); X = r.standard_normal((N, p)); X = X - X.mean(0); X = np.linalg.qr(X)[0] * np.sqrt(N); y = X[:, :k].sum(1); y = y + np.sqrt(k / s) * r.standard_normal(N); m, o = G.Model(X, y), L.Linear(X, y); S = list(range(k)); st = m.state(0, [(("x", j), ()) for j in S]); yc = y - y.mean(); q = 1 - ((X[:, :k].T @ yc) ** 2).sum() / N / (yc @ yc)
        a = (L.logsumexp(o.post(S)[0]) - np.log1p(-1 / (p + 1) ** 2) - (st.lp + G.LN2 * (1 + np.log2(1.25)))) / np.log(2); w.append(abs(a - pref(N, k, q))); print(f"  N {N} k {k} s {s:g}: code {a:.2f}, formula {pref(N, k, q):.2f}")
    assert max(w) < 1e-6, w
    print(); SS = (.25, 1, 4, 25, 100, 400, 2500); print("| N | k |" + "".join(f" s = {s:g} |" for s in SS)); print("|" + "---|" * (2 + len(SS)))
    for N in (50, 100, 300, 1000, 10000):
        for k in (1, 3, 10, 20): print(f"| {N} | {k} |" + "".join(f" {pref(N, k, qe(N, k, s)):+.1f} |" for s in SS))
    lim = lambda k, s: ((v := (1 - 1 / T) * s / 2 - k / 2 * np.log(T)), (L.logsumexp(v) - np.log(8)) / np.log(2))[1]; print("| inf | 3 |" + "".join(f" {lim(3, s):+.1f} |" for s in SS)); print("smallest over a wide grid", min(pref(N, k, q) for N in (20, 50, 1000, 10 ** 5) for k in range(0, 11) for q in np.geomspace(1e-8, 1, 200)))
    print("saturated, q = 0:", {(N, k): round(pref(N, k, 0.), 1) for N in (100, 1000) for k in (1, 3)}, "= (N - 1 - k) / 2 log2 30 - 3 =", round((100 - 2) / 2 * np.log2(30) - 3, 1), "for (100, 1)")
