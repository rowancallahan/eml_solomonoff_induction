"""Grades of the stored breadth equations by the rule of audit/audit_cells.py (grid-audit 014e45d; audit/ here is a copy): right / nearly / right_form, three disjoint columns, right is the main number.
usage: python breadth_grade.py results/breadth_*.jsonl   -> results/breadth_grades.jsonl and a markdown table per method (per class: right, nearly, right_form of 8; medians of the errors and of the length)
 right       refit of all constants to the noiseless f matches to 1e-6, no junk term / constant, and the fitted formula is near the truth (audit_cells.judge)
 nearly      not right, but RMS error / sd(f) < 1% in range AND in extrapolation with at most 2x the truth's nodes
 LIMIT GUARD (added 2026-12-22 after seeing two Operon rows, C2_inverse_sq: a - 3.9e6 log(cos(c / x1)), which matches 1/x1^2 only as c -> 0; applied to every method alike, both counts are stored):
             right also requires that the refit moves no coefficient or inner constant by more than a factor of 10 or through 0 (the intercept is exempt). Such a match is right_form, never nearly.
 right_form  match only.   Columns named in a row's `also` (expr_pick, expr_length, expr_default) are graded as methods of their own (pysr_pick, operon_length, ...)."""
import os, sys, json, collections, statistics; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit"))
import numpy as np, sympy as sp, breadth_eqs as E, audit_cells as A
class T:  # audit/truths.py nodes(), copied (that module imports the grid loaders)
    @staticmethod
    def nodes(e):
        if not e.args: return 1
        if e.is_Mul and e.args[0] == -1: return T.nodes(sp.Mul(*e.args[1:]))
        if e.is_Add or e.is_Mul: return sum(map(T.nodes, e.args)) + len(e.args) - 1
        if e.is_Pow and e.exp.is_number and abs(float(e.exp)) in (.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10): v = float(e.exp); return T.nodes(e.base) + 1 + (v < 0 and v != -1)
        return 1 + sum(map(T.nodes, e.args))
np.seterr(all="ignore"); ALSO = dict(expr_pick="_pick", expr_length="_length", expr_default="_default")
def grade(i, s, expr):
    X, y, (Xi, fi), (Xe, fe), m = E.data(i, s); xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2); no = dict(right=False, right_before_guard=False, nearly=False, right_form=False)
    if not expr: return no
    e = sp.sympify(expr, locals=loc)
    if not e.free_symbols or e.has(sp.zoo, sp.nan, sp.I): return no
    e = A.dust(e, xs, Xi); t = m["scale"] * sp.sympify(E.EQ[i][1], locals=loc); ft = m["scale"] * E.f(i, X); q = A.judge(e, xs, X, y, ft, Xi, fi); g = sp.lambdify(xs, e, ["numpy", "scipy"])
    rms = [float(np.nan_to_num(np.sqrt(np.mean((np.broadcast_to(np.asarray(g(*Z.T), float), len(Z)) - f) ** 2)) / f.std(), nan=1e9, posinf=1e9)) for Z, f in ((Xi, fi), (Xe, fe))]; n, nt = T.nodes(e), T.nodes(t)
    old = bool(q["match"] and not q["junk"] and q["near"]); right = bool(old and .1 <= q["lo"] and q["hi"] <= 10); nearly = bool(not old and max(rms) < .01 and n <= 2 * nt)  # limit guard: see the header
    return dict(right=right, right_before_guard=old, nearly=nearly, right_form=bool(q["match"] and not right and not nearly) if not q.get("skipped") else None, rms_in=rms[0], rms_ex=rms[1], nodes=n, nodes_truth=nt, lo=q.get("lo"), hi=q.get("hi"))
if __name__ == "__main__":
    R = []
    for f in sys.argv[1:]:
        for r in map(json.loads, open(f)):
            for col, suf in [("expr", "")] + [(c, s) for c, s in ALSO.items() if c in r]:
                R.append({k: r.get(k) for k in ("id", "s", "cls", "N", "budget", "secs", "status", "rse_in", "rae_in", "rse_ex", "rae_ex", "length", "strict")} | dict(method=r["method"] + suf, expr=r[col][:400]) | grade(r["id"], r["s"], r[col])); print(R[-1]["method"], R[-1]["id"], R[-1]["s"], R[-1]["right"], file=sys.stderr, flush=True)
    open("results/breadth_grades.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R)); med = lambda v: "-" if not (v := [x for x in v if x is not None]) else f"{statistics.median(v):.3g}"
    for me in sorted({(r["method"], r["budget"]) for r in R}):
        Q = [r for r in R if (r["method"], r["budget"]) == me]; print(f"\n### {me[0]} at {me[1]} s ({len(Q)} of 96 rows)\n| class | n | right | nearly | right_form | rel. sq. err in / ex (median) | rel. abs. err in / ex | nodes (truth) |\n|---|---|---|---|---|---|---|---|"); won = 0
        for c in E.CLASSES:
            q = [r for r in Q if r["cls"] == c]; k = lambda a: sum(bool(r[a]) for r in q); won += k("right") >= 4
            print(f"| {c} | {len(q)} | {k('right')} | {k('nearly')} | {k('right_form')} | {med([r['rse_in'] for r in q])} / {med([r['rse_ex'] for r in q])} | {med([r['rae_in'] for r in q])} / {med([r['rae_ex'] for r in q])} | {med([r.get('nodes') for r in q])} ({med([r.get('nodes_truth') for r in q])}) |")
        print(f"\nclasses with at least half right (>= 4 of 8): **{won} of 12**; right {sum(bool(r['right']) for r in Q)}, nearly {sum(bool(r['nearly']) for r in Q)}, right_form {sum(bool(r['right_form']) for r in Q)} of {len(Q)}")
