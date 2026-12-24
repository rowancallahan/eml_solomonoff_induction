"""Grades and tables of the comparison with VaSST.   GA = checkout of grid-audit.   python vasst_report.py grade ROWS.. > GRADED | table GRADED..   undefined = its printed equation has log 0 or a / 0; graded with the constant its own evaluator uses there (guard).
right = one grader for all; main = right after dropping summands below 1% of the spread; close = relative squared error in range < 1e-4.  VaSST's errors come from its own evaluator (own_*).
broken = its score is above the most that exact arithmetic allows for the row's own training error (b_n >= b0 + RSS / 2, log-determinant term <= 0, prior <= 0): a rounding failure of the score, not a property of its rule."""
import sys, json, math, numpy as np
def broken(r):
    import vasst_data as V
    if r.get("lmpse") is None: return None
    y = V.draw(r["block"], r["key"])["y"]; n = len(y); e = r["rmse_train"] / (y.std(ddof=1) if r["scaled"] else 1.); a = 2 + n / 2; top = -n / 2 * math.log(2 * math.pi) + 2 * math.log(2) - a * math.log(2 + n * e * e / 2) + math.lgamma(a) - math.lgamma(2); return bool(r["lmpse"] > top + 1 + .01 * abs(top))
class Z:  # its guarded functions on symbols: log 0 -> log 1e-6, a / 0 -> its limit 1000 sign(a)
    def __init__(s, v): s.v = v
S = lambda a: a.v if isinstance(a, Z) else a
def div(a, b): import sympy as sp; assert (a, b) != (0, 0); return 1000 * sp.sign(a) if b == 0 else a / b
for q, f in dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, truediv=div, pow=lambda a, b: a ** b).items(): setattr(Z, f"__{q}__", lambda s, o, f=f: Z(f(s.v, S(o)))); setattr(Z, f"__r{q}__", lambda s, o, f=f: Z(f(S(o), s.v)))
def guard(t):  # an equation that is undefined as printed (log(x - x)) -> the constant its own evaluator uses there; others unchanged
    import sympy as sp, re; bad = lambda e: e.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
    if not bad(sp.sympify(t)): return t, False
    F = {q: (lambda a, q=q: Z(getattr(sp, q)(S(a)))) for q in ("exp", "sin", "cos", "Abs")} | dict(log=lambda a: Z(sp.log(1e-6 if S(a) == 0 else S(a)))) | {x: Z(sp.Symbol(x)) for x in set(re.findall(r"\bx\d+", t))}
    e = S(eval(t, {"__builtins__": {}}, F)); assert not bad(e), (t, e); return str(e), True
def g(r):
    t, un = guard(r["expr"]); return g1(r | dict(expr=t)) | dict(expr=r["expr"], undefined=un)
def g1(r):
    import vasst_data as V; q = V.grade(r["block"], r["key"], r["expr"]); k = "paper" if r["block"] == "grouped" else r["block"]; x = V.back(r["key"], r["expr"]) if r["block"] == "grouped" else r["expr"]; m = V.grade(k, r["key"], V.main_terms(k, r["key"], x))
    own = dict(mse_in=r["own_mse_in"], mse_ex=r["own_mse_ex"], rmse_heldout=r["own_rmse_heldout"]) if "own_mse_in" in r else {}; return r | q | dict(text_mse_in=q["mse_in"], main=bool(m["right"] or q["right"]), broken=broken(r)) | own
if __name__ == "__main__":
    if sys.argv[1] == "grade":
        from multiprocessing import Pool; R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
        with Pool(1) as P: [print(json.dumps(r, default=float), flush=True) for r in P.imap(g, R)]
    else:
        import pandas as pd; d = pd.DataFrame([json.loads(l) for f in sys.argv[2:] for l in open(f)]); d["scaled"] = d.scaled.fillna("") if "scaled" in d else ""; d["pick"] = d.pick.fillna("") if "pick" in d else ""; d["undefined"] = d.undefined.eq(True); d["close"] = d.mse_in < 1e-4; d["law"] = [str(k).split("/")[0] if b in ("paper", "grouped") else b for b, k in zip(d.block, d.key)]
        a = dict(sets=("right", "size"), right=("right", "sum"), main=("main", "sum"), close=("close", "sum"), mse=("mse_in", "mean"), mse_med=("mse_in", "median"), ex=("mse_ex", "mean"), length=("length", "median"), secs=("secs", "median"), broken=("broken", "sum"), undefined=("undefined", "sum")); s = lambda q: q.astype({c: float for c in ("mse", "mse_med", "ex", "length", "secs")}).to_string(float_format=lambda v: f"{v:.3g}")
        print(s(d.groupby(["block", "method", "scaled", "pick"]).agg(**a)), "\n\nper law"); print(s(d[d.block.isin(["paper", "grouped"])].groupby(["block", "law", "method", "scaled", "pick"]).agg(**a)))
