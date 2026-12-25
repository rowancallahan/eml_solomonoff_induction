"""Development (seeds 755,000+): y = a + b sin(c x1 + c' x2) (even) or a + b sin(c x1^2) (odd): the complete search. usage: SHARD=k/n python sin_dev.py N"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, numpy as np, graph_eml as G, bench_unified as U
def draw(seed):
    rng = np.random.default_rng([seed, 8]); p, N, snr = int(rng.integers(2, 6)), int(rng.choice((100, 300))), rng.choice((5, 20)); i, j = rng.permutation(p)[:2]; c = rng.uniform(.5, 2.5, 2) * rng.choice([-1, 1], 2); b = rng.uniform(1, 3)
    f = lambda X: 1 + b * np.sin(c[0] * X[:, i] + c[1] * X[:, j] if seed % 2 == 0 else c[0] * X[:, i] ** 2); X, Xt = rng.uniform(.5, 3, (2, max(N, 1000), p)); X = X[:N]; F = f(X)
    return X, F + F.std() / snr * rng.standard_normal(N), Xt, f(Xt), f"p{p} N{N} snr{snr} c {c.round(2)}"
if __name__ == "__main__":
    k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    for s in range(755000, 755000 + int(sys.argv[1]))[k::n]:
        X, y, Xt, ft, info = draw(s); t = time.time(); st, d = (lambda g, d: (d["st"], d))(*U.fit(X, y, "normal", seed=s, budget=170, max_gb=3)); m = U.pred(st, Xt)
        print(s, "sin(c.x)" if s % 2 == 0 else "sin(cx^2)", "RIGHT" if U.check(d, Xt, ft, 1e-6)[0] else "no   ", f"mse {np.mean((m - ft) ** 2) / ft.var():.4f} {time.time() - t:.0f}s", info, U.key(st)[:90], flush=True)
