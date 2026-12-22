"""PySR's three model_selection modes on the same fits (random dev cases). usage: cd grid-linear checkout; BUDGET=45 python audit_pysr_pick.py K/N PER_SUITE"""
import os, sys, json, random, types; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp
from pysr import PySRRegressor
k, n = map(int, sys.argv[1].split("/")); C = [(r["suite"], r["case"], r["seed"]) for s, b in (("new_forms", "rand-bench-2"), ("fair_term", "rand-bench-2"), ("random", "rand-bench-2"), ("autofe", "rand-bench-2")) for r in random.Random(f"pick {s}").sample(A.show(b, f"grid_v2_{s}"), int(sys.argv[2]))]
for s, c, sd in C[k::n]:
    X, y, Xc, fc = A.data(s, c, sd); xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); loc = {f"x{j + 1}": v for j, v in enumerate(xs)} | dict(square=lambda a: a ** 2); f = A.truth(s, c, sd, X)
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=int(os.environ["BUDGET"]), parallelism="serial", deterministic=True, random_state=sd % 10 ** 6, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull").fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])])
    E = m.equations_; ok = {}
    for i, q in enumerate(E["equation"]): e = sp.sympify(q, locals=loc); ok[i] = False if not e.free_symbols else (lambda j: bool(j["match"] and not j["junk"] and j["near"]))(A.judge(e, xs, X, y, f, Xc, fc))
    best = E["score"].where(E["loss"] <= 1.5 * E["loss"].min()).idxmax(); assert m.get_best()["equation"] == E.loc[best, "equation"]
    print(json.dumps(dict(suite=s, case=c, seed=sd, best=ok[best], accuracy=ok[E["loss"].idxmin()], score=ok[E["score"].idxmax()], front=any(ok.values()), size=len(E))), flush=True)
