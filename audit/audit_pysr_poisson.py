"""Why does PySR miss on poisson? Fresh draws (seed 50): exact by selection rule, squared and Poisson loss; loss of the truth and of the pick relative to the lowest loss on the front.
usage: cd grid-linear checkout; BUDGET=45 python audit_pysr_poisson.py K/N"""
import os, sys, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, bench_poisson as BP
from pysr import PySRRegressor
k, n = map(int, sys.argv[1].split("/"))
for name, l in [(name, l) for name in ("exp1", "exp2", "inter", "mm", "hill2", "linoff") for l in ("squared", "poisson")][k::n]:
    X, y, Xc, _, fc = BP.sim(name, 1000, 50); f = BP.T[name][2](X, BP.T[name][3]); xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2)
    kw = dict(elementwise_loss="poisson_dev(p, t) = exp(p) - t * p + (t > 0 ? t * log(t) - t : zero(t))") if l == "poisson" else {}
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=int(os.environ["BUDGET"]), parallelism="serial", deterministic=True, random_state=50, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull", **kw).fit(X, y, variable_names=[v.name for v in xs])
    E = m.equations_; ok = []; P = []
    for q in E["equation"]: e = sp.sympify(q, locals=loc); e = sp.exp(e) if l == "poisson" else e; j = A.judge(e, xs, X, y, f, Xc, fc) if e.free_symbols else dict(match=False, junk=0, near=0); ok.append(bool(j["match"] and not j["junk"] and j["near"])); P.append(np.broadcast_to(sp.lambdify(xs, e, "numpy")(*X.T), y.shape))
    sse = np.array([((p - y) ** 2).mean() for p in P]); c = E["complexity"].to_numpy(); best = E.index.get_loc(m.get_best().name); bic = int(np.argmin(1000 * np.log(sse) + c * np.log(1000))); dev = np.array([2 * np.mean(BP.xlogy(y, y / np.maximum(p, 1e-6)) - (y - p)) for p in P]); mdl = int(np.argmin(1000 * dev + c * np.log(1000)))
    print(json.dumps(dict(case=name, loss=l, best=ok[best], length_mse=ok[bic], length_dev=ok[mdl], front=any(ok), n_front=len(ok), best_eq=E["equation"].iloc[best], length_eq=E["equation"].iloc[bic], mse_ratio_best=float(sse[best] / sse.min()), mse_ratio_truth=float(((f - y) ** 2).mean() / sse.min()))), flush=True)
