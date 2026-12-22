"""Check 5, Operon. pyoperon picks its final model by minimum description length with a noise sd ("uncertainty") the user must give. The grid leaves the default.
Same data, same seed, 30 s each: default pick | BIC as implemented (counts constants only) | N log mse + length log N (no rerun needed) | pick with the noise sd estimated from the best front member | truth anywhere on the front. usage: cd grid-linear checkout; python audit_operon.py CELL N WT"""
import sys, os, types, json, time, random; sys.path.insert(0, os.getcwd()); sys.modules["bench"] = types.SimpleNamespace(TARGETS={})
import numpy as np, sympy as sp, rand_base as RB, itertools, bench_classic as BC
from pyoperon.sklearn import SymbolicRegressor
np.seterr(all="ignore"); cell, n = sys.argv[1], int(sys.argv[2]); T = int(os.environ.get("BUDGET", 30)); I = random.Random(f"operon {cell}").sample(range(dict(classic=240, fair_term=120, new_forms=210)[cell]), n)[int(os.environ.get("K", 0))::2]
for i in I:
    D = RB.like(cell, i); X, y = D["X"], D["y"]; loc = {f"X{j + 1}": s for j, s in enumerate(RB.SYM(X.shape[1]))}
    def fit(**k):
        o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=T, n_threads=1, random_state=i, **k).fit(X, y); return o
    ex = lambda o, m: sp.sympify(o.get_model_string(m, 12), locals=loc); near = lambda e: bool(e.free_symbols) and np.nan_to_num(np.abs(sp.lambdify(RB.SYM(X.shape[1]), e, "numpy")(*D["Xt"].T) - D["ft"]).max() / np.abs(D["ft"]).max(), nan=9) < .4  # far from f: not the truth, skip the refit
    ok = lambda e: bool(near(e)) and bool(RB.score(e, D)[0])
    a = fit(); sd = float(np.sqrt(min(np.mean((y - a.evaluate_model(m["tree"], X)) ** 2) for m in a.pareto_front_))); b = fit(uncertainty=[sd])
    print(json.dumps(dict(mode="operon_sel", cell=cell, i=i, truth=D["truth"][:40], sd=sd, default=ok(ex(a, a.model_)), bic=ok(ex(a, min(a.pareto_front_, key=lambda m: m["bayesian_information_criterion"])["tree"])), len_bic=ok(ex(a, min(a.pareto_front_, key=lambda m: len(y) * np.log(m["mean_squared_error"]) + m["length"] * np.log(len(y)))["tree"])), with_sd=ok(ex(b, b.model_)), front=any(ok(ex(a, m["tree"])) for m in a.pareto_front_), default_expr=str(ex(a, a.model_))[:90], sd_expr=str(ex(b, b.model_))[:90])), flush=True)
