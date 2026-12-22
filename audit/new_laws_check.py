"""Debug block only: the grader, with the limit guard, calls every truth right (constants rounded to 6 digits too) and the truth without b x1, or with its sign of b flipped, not right.  cd grid-linear checkout; python new_laws_check.py"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
from limit_guard import bounded; import new_laws as L, audit_cells as A, sympy as sp, re, numpy as np
bad = 0
for D in L.build(L.DEBUG):
    p = D["meta"]["p"]; xs = sp.symbols(f"x1:{p + 1}", positive=True); e = L.sym(D["truth"]); f = np.broadcast_to(sp.lambdify(xs, e, "numpy")(*D["X"].T), len(D["y"])); law, b = D["truth"].rsplit(" + ", 1)
    ok = lambda q: (lambda q, j: bool(j["match"] and not j["junk"] and j["near"] and bounded(q, xs, D["Xt"], D["ft"]) < A.TOL))(A.dust(q, xs, D["Xt"]), A.judge(A.dust(q, xs, D["Xt"]), xs, D["X"], D["y"], f, D["Xt"], D["ft"]))
    r = ok(e), ok(L.sym(re.sub(r"\d+\.\d+", lambda m: f"{float(m[0]):.6g}", D["truth"]))), ok(L.sym(law)), ok(L.sym(f"{law} - {b}")); bad += r != (True, True, False, False); r == (True, True, False, False) or print(D["meta"]["seed"], D["truth"], r)
print("draws graded wrongly:", bad)
