"""Two reported equations per fit: eq = the answer, eq_ic = the answer after the intercept test (rule of branch noise-intercept, Model.icept).  Acts on the reported equation only; the model and the search are not touched.
Test: additive output, noise normal or lognormal (on log y; Poisson and exp output: not tested).  Bayes factor of the constant as an ordinary column of the g-prior, g = N, y not centred, equal odds; a tie drops it:
      a = 0  <=>  N/2 [ln(1 + N rss0 / z'z) - ln(1 + N rss / z'z)] <= ln(1 + N) / 2,  rss0 = the refit with a = 0 (started at the constants found and at the model's fixed starts).
An equation without intercept is right only if the noiseless target has none (refit intercept < tol max|f|)."""
import time, numpy as np
from scipy.optimize import least_squares

LIMIT = 60.  # seconds for all refits of one test: steps are capped from the measured time of one function call (scipy counts steps only: each costs one call per constant more).  A test that hits the cap is marked eq_ic.cut (its refit may be too poor to drop the intercept)

def icept(m, st):
    import model as M
    K, z = len(st.trees), m.z @ m.z
    if st.top or not K or m.noise == "poisson": return st
    w, t = m.work(0); sw = np.sqrt(w); f = lambda u: m.res(0, m.design(st.trees, u[K:])[:, 1:] @ u[:K]); best, rss1 = None, np.sum(m.res(0, m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]) ** 2)
    S = [[m.init(e, d + 4 * st.trees[:i].count(e)) for i, e in enumerate(st.trees)] for d in range(M.NST)] if any(map(M.nth, st.trees)) else []
    S = [st.v[1 + K:]] + [np.array([c for q in s for c in q], float) for s in S if None not in s]; t0 = time.time(); [f(np.r_[st.v[1:1 + K], S[0]]) for _ in range(5)]; cap = int(LIMIT / len(S) / max((time.time() - t0) / 5, 1e-6) / (len(st.v) + 1)); st.cut = False
    for th in S:
        D = m.design(st.trees, th)[:, 1:]
        if not (np.isfinite(D).all() and np.abs(D).max() < 1e12) or K + len(th) >= m.N: continue
        u = np.r_[np.linalg.lstsq(D * sw[:, None], t * sw, rcond=None)[0], th]
        r = least_squares(f, u, method="lm", x_scale=np.abs(u) + 1e-12, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max(min(100 * (len(u) + 1), cap), 5)); st.cut |= r.status == 0; J = r.jac / (np.linalg.norm(r.jac, axis=0) + 1e-300); sv = np.linalg.svd(J, compute_uv=False)
        if np.isfinite(r.fun).all() and (np.abs(r.fun) < m.big).all() and sv[-1] > M.RANK * sv[0] and (best is None or r.cost < best.cost): best = r
    if best is None or m.N / 2 * (np.log1p(m.N * 2 * best.cost / z) - np.log1p(m.N * rss1 / z)) > np.log1p(m.N) / 2: return st
    q = M.State(0, st.trees, st.lev, st.lpr, np.r_[0., best.x]); q.cut = st.cut; return q if m.finite([q]) else st  # lev, lpr: those of the answer (the test is no part of the score)

def answers(d): return dict(eq=d["st0"], eq_ic=d["st"]) if "st0" in d else dict(eq=d["st"], eq_ic=icept(d["m"], d["st"]))  # from the freeze on the test is part of the model (Model.icept)
def fields(A, p):  # equation (6 digits, as in every older grid), structure and all digits of (a, b, constants)
    import bench_unified as U, bench_suites as BS
    return {k: v for n, q in A.items() for k, v in {n: BS.equation(q, p), n + ".key": U.key(q), n + ".top": int(q.top), n + ".trees": repr(q.trees), n + ".v": q.v.tolist(), n + ".icept": q is A["eq"]}.items()} | ({"eq_ic.cut": getattr(A["eq_ic"], "cut", False)} if "eq_ic" in A else {})
def grades(A, f):  # f(state, dropped) -> {field: value}, once if both are the same equation
    g = f(A["eq"], False); return {n + "." + k: v for n, r in (("eq", g), ("eq_ic", g if A["eq_ic"] is A["eq"] else f(A["eq_ic"], True))) for k, v in r.items()}
def check(r, st, X, f, tol, dropped):  # bench_unified.check
    import bench_unified as U
    ok, info = U.check(r | dict(st=st), X, f, tol); return bool(ok and (not dropped or abs(info["v"][0]) < tol * np.abs(f).max())), info
def errors(st, pts, med):  # relative to the training median; a non-finite prediction = 1
    import bench_unified as U
    out = {}
    for n, p in zip(("in", "ex"), pts):
        if p is None: continue
        pr, f = U.pred(st, p[0]), p[1]; bad = not np.isfinite(pr).all(); out |= {"mse_" + n: 1. if bad else float(((pr - f) ** 2).mean() / ((med - f) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - f).mean() / np.abs(med - f).mean()), "nonfinite_" + n: bad}
    return out
