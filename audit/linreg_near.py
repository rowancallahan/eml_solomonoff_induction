"""linreg by the grade of the other suites (structure matches after a refit, no junk, constants near the truth), next to the support-only count and the separate-coefficients count.  Rows without a stored equation (ss, susie, susie_pairs, susier, susier_pairs) are left out."""
import json, collections, multiprocessing, sympy as sp, audit_cells as A, truths as T, linreg_ties as LT
def one(r):
    X, y, Xc, fc = A.data("linreg", r["case"], r["seed"]); xs = sp.symbols(f"x1:{X.shape[1] + 1}", real=True); e = sp.sympify(r["full"], locals={str(v): v for v in xs}); q = A.judge(e, xs, X, y, T.fun("linreg", r["case"], r["seed"])(X), Xc, fc); return r["method"], bool(q["match"] and not q["junk"] and q["near"])
if __name__ == "__main__":
    R = [r for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if r["suite"] == "linreg"]; Q = [json.loads(l) for l in open(f"{A.ROOT}/results/audit_linreg_ties.jsonl")]
    src = {(m, c, k): r for m, s, c, k, r, w in A.linrows()} | {(m, c, k): r for m, s, c, k, r, w in A.rows() if s == "linreg" and m in ("combined", "v2_new", "v2")}; J = []
    for r in R:
        q = src[r["method"], r["case"], r["seed"]]
        if r["right"] and q.get("expr"): J.append(r | dict(full=q["expr"] if r["method"] not in ("operon", "pysr_pick") else LT.raw(r["method"], q, *A.data("linreg", r["case"], r["seed"])[:2])))
    with multiprocessing.Pool(4) as P: W = P.map(one, J)
    c = collections.Counter; n, a, b, s = c(r["method"] for r in R), c(r["method"] for r in R if r["right"]), c(m for m, w in W if w), c(q["method"] for q in Q if q["separate"]); u = c(r["method"] for r in R if r["right"]); u.subtract(r["method"] for r in J)
    print("| method | rows | right inputs and product (now) | and constants near (other suites' grade) | no equation stored | and separate coefficients |\n|" + "---|" * 6); [print(f"| {m} | {n[m]} | {a[m]} | {b[m]} | {u[m]} | {s[m] if m not in ("ss", "susie", "susie_pairs", "susier", "susier_pairs", "susier_Lp") else a[m]} |") for m in sorted(n, key=lambda m: -a[m])]
