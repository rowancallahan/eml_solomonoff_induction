"""Splits the FALSE NEG rows: does the formula match with only its own floats free (scorer bug), or only with an added scale per term (scorer rule differs between suites)? usage: cd grid-linear; python audit_neg.py WT com*.jsonl"""
import sys, os, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]; import audit_common as A, numpy as np, sympy as sp
from scipy.optimize import least_squares
np.seterr(all="ignore"); K = {(r["src"], r["suite"], r["method"], r["case"]) for f in sys.argv[2:] for r in map(json.loads, open(f)) if r["v"] == "exact" and not r["stored"]}
for src, s, m, c, ex, expr, cut, get in A.rows(sys.argv[1]):
    if (src, s, m, c) not in K: continue
    Xc, fc, tol = get(); xs = sp.symbols(f"x1:{Xc.shape[1] + 1}", **({"positive": True} if Xc.min() > 0 else {"real": True})); e = sp.sympify(expr, locals={f"x{j + 1}": x for j, x in enumerate(xs)} | {f"X{j}": x for j, x in enumerate(xs)})
    fl = sorted(e.atoms(sp.Float), key=float); cs = sp.symbols(f"k0:{len(fl) + 1}"); g = sp.lambdify([cs, xs], e.xreplace(dict(zip(fl, cs))), ["numpy", "scipy"]); mu = lambda z: np.broadcast_to(np.asarray(g([*z, 0], list(Xc.T)), float), fc.shape)
    z = np.array([float(f) for f in fl]); z = least_squares(lambda z: np.nan_to_num(mu(z) - fc, nan=1e6), z, x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000).x if len(z) else z
    err = np.abs(mu(z) - fc).max() / np.abs(fc).max(); print("SCORER BUG " if err < tol else "needs scale", src, s, m, c, "%.0e" % err, "|", str(e)[:120], flush=True)
