"""Side count: rows graded right although the match exists only in a limit (sin(.1 x) with a huge factor for x, log(cos(c x)) for x^2).  Found by the runner of branch breadth.
A right row fails the guard if NO match (error < TOL) exists with every coefficient and inner constant within a factor 10 of its stored value and with its sign; the intercept is free (bounded refit, 8 starts).
Only rows whose refit moved a constant by 90% or more can fail (linreg: all right rows are looked at).  Existing results: footnote only, the main grade has no guard.  The 360 new laws: part of the main grade (notes/new_law_test_plan.md).
cd grid-linear checkout; python limit_guard.py -> results/audit_limit_guard.jsonl (one line per row looked at; done rows are kept) and right_guarded in audit_cells.jsonl"""
import os, sys, re, json, collections, multiprocessing; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, sympy as sp, numpy as np; from scipy.optimize import least_squares
LINEAR = ("boom", "susie", "susier", "susier_Lp", "susier_pairs", "susie_pairs", "ss", "lasso")  # linear by construction, no equation stored
def bounded(e, xs, Xc, fc, width=np.log(10)):  # smallest max error / max|f| with all constants within a factor 10
    T = [t.as_coeff_Mul() for t in sp.Add.make_args(e)]; T = [(float(c), t) for c, t in T if t.free_symbols]; fl = sorted({q for _, t in T for q in t.atoms(sp.Float)}, key=float); cs = sp.symbols(f"k0:{len(fl)}"); g = sp.lambdify([cs, xs], [t.xreplace(dict(zip(fl, cs))) for _, t in T], ["numpy", "scipy"]); v0 = np.array([c for c, _ in T] + [float(q) for q in fl]); m = len(T); s = np.abs(fc).max(); best = np.inf
    def res(u): v = v0 * np.exp(u); q = sum(c * np.broadcast_to(np.asarray(z, float), len(fc)) for c, z in zip(v[:m], g(list(v[m:]), list(Xc.T)))); r = (q - fc) / s; return np.nan_to_num(r - r.mean(), nan=1e3, posinf=1e3, neginf=-1e3)
    for i in range(8):
        r = least_squares(res, np.random.default_rng(i).uniform(-1, 1, len(v0)) * (i > 0), bounds=(-width, width), x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400); best = min(best, np.abs(r.fun).max())
        if best < A.TOL: break
    return float(best)
def check(r):
    X, _, Xc, fc = A.data(r["suite"], r["case"], r["seed"]); xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True})); k = {q: r.get(q) for q in ("id", "suite", "method", "case", "seed", "expr", "truth")}
    if not r.get("expr") or len(r["expr"]) >= 300: raw = r["raw"]; flat = r["method"] in LINEAR if not raw else not re.search(r"[a-z]+\(|/|\*\*|\^", re.sub(r"\de[-+]?\d", "0", raw)); return k | dict(err10=None, limit=False if flat else None)  # full text: only sums and products of inputs cannot be a limit; else not checkable
    err = bounded(sp.sympify(r["expr"], locals={v.name: v for v in xs}), xs, Xc, fc); return k | dict(err10=err, limit=err >= A.TOL)
def main():
    x = sp.symbols("x1:2", positive=True); X = np.random.default_rng(0).uniform(.5, 5, (500, 1)); b = lambda s, f: bounded(sp.sympify(s, locals={"x1": x[0]}), x, X, f); assert b("9.1*sin(0.11*x1)", X[:, 0]) > A.TOL and b("0.1*(20.*x1 + 5.) ", 2 * X[:, 0] + 1) < A.TOL and b("2.0*x1 + 0.3", 2.1 * X[:, 0] + 7) < A.TOL
    P, C = f"{A.ROOT}/results/audit_limit_guard.jsonl", f"{A.ROOT}/results/audit_cells.jsonl"; R = [r for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if r["right"] and not r.get("copied") and (r["suite"] == "linreg" or (r.get("move") or 0) >= .9)]
    old = {r["id"]: r for r in map(json.loads, open(P)) if "id" in r}; new = [r for r in R if r["id"] not in old or old[r["id"]]["limit"] is None]; W = {(m, s, c, k): r.get("model") or r.get("expr") for m, s, c, k, r, _ in A.rows()} if any(len(r.get("expr") or "") % 300 == 0 for r in new) else {}; new = [r | dict(raw=W.get((r["method"], r["suite"], r["case"], r["seed"]))) for r in new]; print(len(R), "rows to guard,", len(new), "new", file=sys.stderr)
    with multiprocessing.Pool(4) as p: old |= {r["id"]: r for r in p.imap_unordered(check, new)}
    G = [old[r["id"]] for r in R]; open(P, "w").write("".join(json.dumps(r) + "\n" for r in G)); cell = lambda r: (r["suite"] if r["suite"] != "linreg" else "linreg_interaction" if "int" in r["case"] else "linreg_no_interaction", r["method"]); L = collections.Counter(cell(r) for r in G if r["limit"]); U = collections.Counter(cell(r) for r in G if r["limit"] is None)
    Q = [r | dict(limit_only=L[r["suite"], r["method"]], guard_unknown=U[r["suite"], r["method"]], right_guarded=r["right"] - L[r["suite"], r["method"]]) for r in map(json.loads, open(C))]; open(C, "w").write("".join(json.dumps(r) + "\n" for r in Q)); print("right only in a limit:", dict(L), "| not checkable:", dict(U))
    for r in G:
        if r["limit"] and r["id"] in {q["id"] for q in new}: print(f"  {r['err10']:.1e}", r["suite"], r["method"], r["case"], r["seed"], r["expr"][:130])
if __name__ == "__main__": main()
