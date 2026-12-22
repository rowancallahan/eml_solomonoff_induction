"""The ONE reported equation of a fit of this branch: st, predict = answer(r) with r = one of the two results of bench_unified.fit. usage: python answer.py (self-check)
Graph answer: r["st"], as before. Linear answer (r["m"].beta is set): r["st"] is NOT the answer; it is the joint MAP of (subset, dense term on / off), scales summed out, posterior-mean coefficients; dense = all p inputs."""
import numpy as np, linear as L, bench_unified as U
def answer(r):  # -> trees, top, predict(X)
    m = r["m"]; f = getattr(m, "linear", None)
    if not (f and m.beta): return r["st"].trees, r["st"].top, lambda X: U.pred(r["st"], X)
    o = f["m"]; lp, d, S, g = max(((L.logsumexp(g), d, S, g) for S, q in o.seen.items() for d, g in ((0, q[:1]), (1, q[1:]))), key=lambda t: t[0]); w = np.exp(g - lp)
    b = sum(w[i, t] * o.coef((i + d, t), list(S)) for i in range(len(g)) for t in range(w.shape[1])) / o.sd; return tuple(("x", int(j)) for j in (range(o.p) if d else S)), 0, lambda X: o.ym + (X - o.mu) @ b
if __name__ == "__main__":
    r = np.random.default_rng(0); X = r.standard_normal((100, 5)); y = X[:, 0] - X[:, 1] + .5 * r.standard_normal(100); g, d = U.fit(X, y, "normal", seed=0, budget=20, max_gb=3.5); T, top, f = answer(d); assert set(T) >= {("x", 0), ("x", 1)} and np.var(y - f(X)) < .4, T; print(T, d["m"].beta is not None)
