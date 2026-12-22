"""PySR on fresh rand_rand draws (seeds 3000+, not in the grid): strict verdict of the default "best" pick, of the length rule N log mse + complexity log N, and of any front member. usage: cd grid-linear checkout; BUDGET=45 python audit_pysr_random.py K/N NDRAWS"""
import os, sys, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, bench_rand as BR
from pysr import PySRRegressor
k, n = map(int, sys.argv[1].split("/"))
for seed in range(3000, 3000 + int(sys.argv[2]))[k::n]:
    D = BR.sim_rand(seed); X, y, Xc, fc = D["X"], D["y"], D["Xt"], np.asarray(D["ft"], float); f = A.rand_truth("rand_rand", seed); xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True})); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2); N = len(y)
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=int(os.environ["BUDGET"]), parallelism="serial", deterministic=True, random_state=seed, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull").fit(X, y, variable_names=[v.name for v in xs])
    E = m.equations_; J = [A.judge(e, xs, X, y, f, Xc, fc) if (e := sp.sympify(q, locals=loc)).free_symbols else dict(match=False, junk=0, near=0) for q in E["equation"]]; S = [bool(j["match"] and not j["junk"] and j["near"]) for j in J]; b = E.index.get_loc(m.get_best().name); L = int(np.argmin(N * np.log(E["loss"]) + E["complexity"] * np.log(N)))
    print(json.dumps(dict(seed=seed, fam=D["meta"]["fam"], snr=D["meta"].get("snr"), N=N, best=S[b], length=S[L], front=any(S), front_lenient=any(j["match"] for j in J), best_eq=E["equation"].iloc[b], length_eq=E["equation"].iloc[L])), flush=True)
