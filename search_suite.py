"""Search-miss suite (notes/search.md): runs where the true structure outscores the MAP of fbadc8b. usage: SHARD=k/n python search_suite.py [substr] > out.jsonl
row: recovered, map lp, truth lp (hand-built forms, best kept), d = truth - map (> 0: still a search miss), solved = recovered or d <= .05."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, numpy as np
from fractions import Fraction as Fr
import graph_eml as G, bench_unified as U, bench_classic as BC, bench_wide as BW, bench_odd as BO, bench_poisson as BP
x = [("x", j) for j in range(50)]; ln = lambda e: ("ln", e); mul = lambda a, b: ("mul", a, b); div = lambda a, b: ("div", a, b)
F = {  # target -> [(top, [roots])]
    "sp50a": [(1, x[:3])], "sp50b": [(1, [x[j] for j in BP.S3])], "nguyen10": [(0, [mul(("sin", x[0]), ("cos", x[1]))])], "exp(.5x1)+x2x3": [(0, [("exp", ("sc", x[0])), mul(x[1], x[2])])],
    "I.12.2": [(0, [div(mul(x[0], x[1]), mul(x[2], ("sq", x[3])))]), (1, [ln(x[j]) for j in range(4)]), (0, [mul(div(x[0], x[2]), div(x[1], ("sq", x[3])))])],
    "I.13.12": [(0, [mul(mul(x[0], x[1]), ("sub", ("inv", x[3]), ("inv", x[2])))]), (0, [mul(mul(x[0], x[1]), div(("sub", x[2], x[3]), mul(x[2], x[3])))]), (0, [div(mul(mul(x[0], x[1]), ("sub", x[2], x[3])), mul(x[2], x[3]))])],
    "I.6.2": [(0, [div(("exp", ("sc", ("sq", div(x[0], x[1])))), x[1])]), (1, [("sq", div(x[0], x[1])), ln(x[1])])],
    "Doppler": [(0, [div(mul(x[0], x[2]), ("sub", x[2], x[1]))]), (1, [ln(x[0]), ln(x[2]), ln(("sub", x[2], x[1]))]), (0, [mul(x[0], ("inv", ("sh", ("sc", div(x[1], x[2]), Fr(-1)), Fr(1))))])],
    "Bateman": [(0, [("exp", ("sc", x[0])), ("exp", ("sc", x[0]))])]}
def ng10(seed): X = np.random.default_rng(0).uniform(0, 1, (100, 2)); f = lambda Z: 2 * np.sin(Z[:, 0]) * np.cos(Z[:, 1]); Xg = np.random.default_rng(1).uniform(0, 1, (2000, 2)); return X, f(X) + .01 * np.sqrt(np.mean(f(X) ** 2)) * np.random.default_rng(seed).standard_normal(100), Xg, f(Xg)
def pois(name, seed): X, y, Xt, _, mut = BP.sim(name, 1000, seed); return X, y, Xt, mut
def odd(name, seed): D = BO.sim(name, seed); return D["X"], D["y"], D["Xg"], D["fg"]
WN = ["I.6.2 normal(th; sig)", "I.13.12 G m1 m2 (1/r2 - 1/r1)", "I.12.2 Coulomb q1 q2/(4 pi eps r^2)"]
CASES = [("sp50a", 2, "poisson", 1e-6, pois), ("sp50b", 1, "poisson", 1e-6, pois), ("sp50b", 2, "poisson", 1e-6, pois), ("nguyen10", 0, "normal", 1e-6, lambda n, s: ng10(s)), ("nguyen10", 1, "normal", 1e-6, lambda n, s: ng10(s)),
         ("exp(.5x1)+x2x3", 1, "normal", 1e-6, odd)] + [(n, s, "normal", 1e-8, lambda n, s: BW.data(n, "abs", s)) for n, S in zip(WN, ((0, 1, 2), (0, 1, 2), (0, 1))) for s in S] \
        + [("Doppler f0 c/(c - v)", 2, "normal", 1e-6, lambda n, s: BC.data(n, .05, s))] + [("Bateman 5(exp(-0.2 t) - exp(-1.5 t))", s, "normal", 1e-6, lambda n, s: BC.data(n, .01, s, n=1000)) for s in (0, 1)]
def truth(m, name):
    S = [m.state(top, [(G.canon(e), None) for e in roots]) for top, roots in next(v for k, v in F.items() if name.startswith(k))]; return max(S + [m.polish(s) for s in S if np.isfinite(s.lp)], key=lambda s: s.lp)
if __name__ == "__main__":
    for name, seed, noise, tol, load in U.shard([c for c in CASES if not sys.argv[1:] or sys.argv[1] in c[0]]):
        X, y, Xg, fg = load(name, seed); r = U.fit1(X, y, noise, seed=seed); ok, _ = U.check(r, Xg, fg, tol); st = r["st"]; T = truth(r["m"], name); d = float(T.lp - st.lp)
        U.emit(dict(target=name[:24], seed=seed, recovered=ok, solved=bool(ok or d <= .05), d=round(d, 2), lp=round(st.lp, 2), truth_lp=round(T.lp, 2), key=U.key(st)[:120], expanded=r["expanded"], sweeps=r["sweeps"], secs=round(r["secs"], 1), n_scored=r["n_scored"]))
