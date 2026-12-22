"""Do BMS and gplearn find a truth and then not return it? 16 fresh cases (8 random draws, 8 new_forms at seed 50; none in the grid). Judged by the strict rule: the returned formula, and the 60 best formulas visited
(BMS: by description length, every temperature; gplearn: by fitness, and by N log mse + length log N, over the last generation and all its ancestors: gplearn drops the rest). usage: cd grid-linear checkout; BMS_DIR=.. BUDGET=45 python audit_found_lost.py bms|gplearn K/N"""
import os, sys, json, random; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, pandas as pd, bench_rand as BR, bench_classic as BC, new_forms as NF; from rand_like import box_data, RMS
pkg, (k, n) = sys.argv[1], map(int, sys.argv[2].split("/")); T0 = float(os.environ.get("BUDGET", 45)); C = [("rand", s) for s in (3003, 3005, 3008, 3009, 3012, 3015, 3020, 3021)] + [("new_forms", c) for c in ("N07 Weber-Fechner", "N14 Lennard-Jones 12-6", "N17 Beer-Lambert", "N28 Breit-Wigner", "N30 discharge", "N33 standing wave", "N36 norm in 3D", "N39 two products")]
def bms(X, y, SYM):
    d = os.environ["BMS_DIR"]; sys.path[:0] = [d, d + "/Prior"]; import bms as B; p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; V = {}
    P = B.available_priors(d + "/Prior"); nv = min((a[0] for a in P if a[0] >= p), default=39); pr = max((a for a in P if a[0] == nv and (a[1] <= 10 or p > 39)), key=lambda a: a[1])  # as rand_base.bms
    b = B.BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=min(pr[1], 10), prior_par=pr[3], seed=0, quiet=True); up = type(b)._update_mdl
    def rec(self):
        for t in self._trees():
            e = float(t.E); s = str(t)
            if e < V.get(s, (np.inf,))[0] - 1e-9: V[s] = (e, t.pr(show_pow=True), dict(list(t.par_values.values())[0]))
        up(self)
    type(b)._update_mdl = rec; b.sample(max_time=T0, quiet=True); L = dict(zip(c, SYM)) | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=sp.gamma); f = lambda s, pv: sp.sympify(s, locals=L | {q: sp.Float(v) for q, v in pv.items()})
    m = b.mdl_model; W = {round(v[0], 6): v for v in sorted(V.values(), key=lambda v: -v[0])}; W = sorted(W.values(), key=lambda v: v[0])[:60]; return f(m.pr(show_pow=True), list(m.par_values.values())[0]), [f(s, pv) for _, s, pv in W], len(V), None
def gplearn(X, y, SYM):
    from gplearn.genetic import SymbolicRegressor; from gplearn.functions import make_function  # as bench_classic.run_gplearn
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1)), random_state=0, n_jobs=1).fit(X, y)
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: sp.Integer(1) if b == 0 else a / b, sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.Integer(0) if a == 0 else sp.log(sp.Abs(a)), sin=sp.sin, cos=sp.cos, inv=lambda a: sp.Integer(1) if a == 0 else 1 / a, exp=sp.exp) | {f"X{j}": s for j, s in enumerate(SYM)}
    f = lambda q: sp.sympify(eval(str(q), {"__builtins__": {}}, ops)); Q = {str(q): q for g in m._programs for q in g if q is not None}.values(); N = len(y); mse = {id(q): max(float(np.mean((np.nan_to_num(q.execute(X), nan=1e9) - y) ** 2)), 1e-300) for q in Q}; R = sorted(Q, key=lambda q: N * np.log(mse[id(q)]) + q.length_ * np.log(N))
    fit = sorted(Q, key=lambda q: q.raw_fitness_)[:60]; return f(m._program), [f(q) for q in {id(q): q for q in R[:60] + fit}.values() if q.length_ < 60], len(Q), f(R[0])
for kind, c in C[k::n]:
    if kind == "rand": D = BR.sim_rand(c); X, y, Xc, fc = D["X"], D["y"], D["Xt"], np.asarray(D["ft"], float); ft = A.rand_truth("rand_rand", c)
    else: g = lambda X: NF.NEW[c][0](*X.T); X, y, Xc, fc = box_data(g, NF.NEW[c][1], RMS(random.Random(c).choice(list(BC.LVL))), seed=50); ft = g(X)
    xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True}))
    def ok(e):
        if not e.free_symbols or e.has(sp.zoo, sp.nan, sp.I): return False
        j = A.judge(e, xs, X, y, ft, Xc, fc); return bool(j["match"] and not j["junk"] and j["near"])
    e, V, nv, alt = (bms if pkg == "bms" else gplearn)(X, y, xs); r = next((i for i, v in enumerate(V) if ok(v)), None); print(json.dumps(dict(pkg=pkg, case=c, N=len(y), returned=ok(e), found_rank=r, length_rule=alt is not None and ok(alt), visited=nv, expr=str(e.evalf(4))[:120], found=r is not None and str(V[r].evalf(4))[:100])), flush=True)
