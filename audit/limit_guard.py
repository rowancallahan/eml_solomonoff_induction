"""Rows graded right although the refit moves a coefficient or inner constant by more than a factor 10 or through 0 (a match that exists only in a limit; found by the runner of branch breadth).  Reports, changes no grade.
flip       the refit that the grader happened to find moved one: also hits exact truths in which a scale can wander between two constants, e.g. x1*(a*x2/x3**2 + b)
flip_real  NO match exists with every constant within a factor 10 of its stored value and with its sign (intercept free): bounded refit, 8 starts
cd grid-linear checkout; python limit_guard.py -> results/audit_limit_guard.jsonl"""
import os, sys, json, inspect; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, sympy as sp, numpy as np; from scipy.optimize import least_squares
s = inspect.getsource(A.judge); a = "move=float(move), "; assert s.count(a) == 1; exec(s.replace(a, a + "moves=[float(v) for v in np.r_[b[1:] / b0[1:], th / z0]], old=[*map(float, b0[1:]), *map(float, z0)], new=[*map(float, b[1:]), *map(float, th)], "), A.__dict__)
R = [r for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if r["right"] and not r.get("copied") and (r.get("move") or 0) >= .9 and r["suite"] != "linreg"]; print(len(R), "right rows with a move >= 90%"); A.WIDTH = np.log(10)
def bounded(e, xs, Xc, fc):  # smallest max error / max|f| with all constants within a factor 10
    T = [t.as_coeff_Mul() for t in sp.Add.make_args(e)]; T = [(float(c), t) for c, t in T if t.free_symbols]; fl = sorted({q for _, t in T for q in t.atoms(sp.Float)}, key=float); cs = sp.symbols(f"k0:{len(fl)}"); g = sp.lambdify([cs, xs], [t.xreplace(dict(zip(fl, cs))) for _, t in T], ["numpy", "scipy"]); v0 = np.array([c for c, _ in T] + [float(q) for q in fl]); m = len(T); s = np.abs(fc).max(); best = np.inf
    def res(u): v = v0 * np.exp(u); q = sum(c * np.broadcast_to(np.asarray(z, float), len(fc)) for c, z in zip(v[:m], g(list(v[m:]), list(Xc.T)))); r = (q - fc) / s; return np.nan_to_num(r - r.mean(), nan=1e3, posinf=1e3, neginf=-1e3)
    for i in range(8): r = least_squares(res, np.random.default_rng(i).uniform(-1, 1, len(v0)) * (i > 0), bounds=(-A.WIDTH, A.WIDTH), x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400); best = min(best, np.abs(r.fun).max())
    return float(best)
def error(r): X, _, Xc, fc = A.data(r["suite"], r["case"], r["seed"]); xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True})); assert len(r["expr"]) < 300; return bounded(sp.sympify(r["expr"], locals={v.name: v for v in xs}), xs, Xc, fc)
W = {(m, s, c, k): (r, w) for m, s, c, k, r, w in A.rows()}; out = []
for r in R:
    q = A.one(r["method"], r["suite"], r["case"], r["seed"], *W[r["method"], r["suite"], r["case"], r["seed"]]); assert q["strict"], r["id"]
    out.append(dict({k: r[k] for k in ("suite", "method", "case", "seed", "expr", "truth", "nodes", "nodes_truth", "ratio")}, old=q["old"], new=q["new"], flip=min(q["moves"]) < .1 or max(q["moves"]) > 10))
for r in out: r["err10"] = error(r) if r["flip"] else None; r["flip_real"] = r["flip"] and r["err10"] >= A.TOL
open(f"{A.ROOT}/results/audit_limit_guard.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out))
for r in out:
    if r["flip"]: print("LIMIT" if r["flip_real"] else "scale only", f"{r['err10']:.1e}", r["suite"], r["method"], r["case"], r["seed"], "|", r["expr"][:110], "| truth", r["truth"][:60])
import collections; [print(n, dict(collections.Counter((r["method"], r["suite"]) for r in out if r[n]))) for n in ("flip", "flip_real")]
