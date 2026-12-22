"""linreg, a stricter reading of "right": the inputs (and product) are right AND the structure can hold the truth's separate coefficients.  Every number printed in the RAW equation is a free constant (exponents fixed; an input without a number keeps coefficient 1);
it passes if some values of these constants give the truth to the audit's tolerance.  1.44*(x27 + x31) fails for 1.59*x27 + 1.32*x31.  combined, v2: the structure is a list of inputs / products, one coefficient each, asserted from "key".  -> results/audit_linreg_ties.jsonl"""
import json, re, multiprocessing, numpy as np, audit_cells as A, truths as T
from scipy.optimize import least_squares
F = dict(exp=np.exp, log=np.log, sqrt=np.sqrt, sin=np.sin, cos=np.cos, square=np.square, abs=np.abs, Abs=np.abs, __builtins__={})
def raw(m, r, X, y):
    if m == "sissopp": return r["dims"][r["dim"] - 1]["expr"]
    if m == "pysr_pick": import pysr_pick as P; return r["front"][P.pick(X, y, r["front"])]["expr"]
    if m == "operon": import operon_pick as P; return r["front"][P.pick(X, y, r["front"])["mdl"]]["expr"].replace("X", "x").replace("^", "**")
    if m == "pysr": v = lambda e: np.broadcast_to(np.asarray(eval(e, F, {f"x{j + 1}": X[:, j] for j in range(X.shape[1])}), float), len(X)); q = [np.abs(v(f["expr"]) - v(r["expr"])).max() for f in r["front"]]; assert min(q) < 1e-3, min(q); return r["front"][int(np.argmin(q))]["expr"]
    return r["expr"]
def one(a):
    m, c, k, r = a
    if m in ("combined", "v2", "v2_new"): assert all(re.fullmatch(r"x\d+|mul\(x\d+, x\d+\)", t) for t in r["key"].split(" + ")), r["key"]; return dict(method=m, case=c, seed=k, separate=True, raw=r["key"])
    X, y, *_ = A.data("linreg", c, k); X = X[:400]; f = T.fun("linreg", c, k)(X); e = raw(m, r, *A.data("linreg", c, k)[:2]); z = []; g = re.sub(r"(\*\*\s*\(?\s*)?(?<![\w.])(\d+\.?\d*(?:[eE][-+]?\d+)?)(?![\w.])", lambda q: q[0] if q[1] else (z.append(float(q[2])), f"t[{len(z) - 1}]")[1], e)
    loc = {f"x{j + 1}": X[:, j] for j in range(X.shape[1]) if re.search(rf"\bx{j + 1}\b", g)}; h = lambda t: np.nan_to_num(np.broadcast_to(np.asarray(eval(g, F, loc | dict(t=t)), float), len(X)) - f, nan=1e6, posinf=1e6, neginf=-1e6) / np.abs(f).max(); rng = np.random.default_rng(0); z = np.array(z)
    err = min(np.abs(least_squares(h, z * (1 + s * rng.standard_normal(len(z))), x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200).fun).max() for s in (0, .1, .5, 1)); return dict(method=m, case=c, seed=k, separate=bool(err < A.TOL), err=float(err), raw=e[:300])
if __name__ == "__main__":
    right = {(r["method"], r["case"], r["seed"]) for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if r["suite"] == "linreg" and r["right"]}
    J = [(m, c, k, r) for m, s, c, k, r, w in A.linrows() if (m, c, k) in right and (r.get("expr") or r.get("key"))] + [(m, c, k, r) for m, s, c, k, r, w in A.rows() if s == "linreg" and m in ("combined", "v2_new", "v2") and (m, c, k) in right]; J = list({q[:3]: q for q in J}.values())
    with multiprocessing.Pool(4) as P, open(f"{A.ROOT}/results/audit_linreg_ties.jsonl", "w") as o: [print(json.dumps(q), file=o) for q in P.imap(one, J)]
