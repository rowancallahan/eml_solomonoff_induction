"""Grades and tables of the comparison with VaSST.   GA = checkout of grid-audit.   python vasst_report.py grade ROWS.. > GRADED | table GRADED..
right = one grader for all; main = right after dropping summands below 1% of the spread; close = relative squared error in range < 1e-4.  VaSST's errors come from its own evaluator (own_*).
broken = its score is above the most that exact arithmetic allows for the row's own training error (b_n >= b0 + RSS / 2, log-determinant term <= 0, prior <= 0): a rounding failure of the score, not a property of its rule."""
import sys, json, math, numpy as np
def broken(r):
    import vasst_data as V
    if r.get("lmpse") is None: return None
    y = V.draw(r["block"], r["key"])["y"]; n = len(y); e = r["rmse_train"] / (y.std(ddof=1) if r["scaled"] else 1.); a = 2 + n / 2; top = -n / 2 * math.log(2 * math.pi) + 2 * math.log(2) - a * math.log(2 + n * e * e / 2) + math.lgamma(a) - math.lgamma(2); return bool(r["lmpse"] > top + 1 + .01 * abs(top))
def g(r):
    import vasst_data as V; q = V.grade(r["block"], r["key"], r["expr"]); k = "paper" if r["block"] == "grouped" else r["block"]; x = V.back(r["key"], r["expr"]) if r["block"] == "grouped" else r["expr"]; m = V.grade(k, r["key"], V.main_terms(k, r["key"], x))
    own = dict(mse_in=r["own_mse_in"], mse_ex=r["own_mse_ex"], rmse_heldout=r["own_rmse_heldout"]) if "own_mse_in" in r else {}; return r | q | dict(text_mse_in=q["mse_in"], main=bool(m["right"] or q["right"]), broken=broken(r)) | own
if __name__ == "__main__":
    if sys.argv[1] == "grade":
        from multiprocessing import Pool; R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
        with Pool(1) as P: [print(json.dumps(r, default=float), flush=True) for r in P.imap(g, R)]
    else:
        import pandas as pd; d = pd.DataFrame([json.loads(l) for f in sys.argv[2:] for l in open(f)]); d["scaled"] = d.scaled.fillna("") if "scaled" in d else ""; d["pick"] = d.pick.fillna(""); d["close"] = d.mse_in < 1e-4; d["law"] = [str(k).split("/")[0] if b in ("paper", "grouped") else b for b, k in zip(d.block, d.key)]
        a = dict(sets=("right", "size"), right=("right", "sum"), main=("main", "sum"), close=("close", "sum"), mse=("mse_in", "mean"), mse_med=("mse_in", "median"), ex=("mse_ex", "mean"), length=("length", "median"), secs=("secs", "median"), broken=("broken", "sum")); s = lambda q: q.astype({c: float for c in ("mse", "mse_med", "ex", "length", "secs")}).to_string(float_format=lambda v: f"{v:.3g}")
        print(s(d.groupby(["block", "method", "scaled", "pick"]).agg(**a)), "\n\nper law"); print(s(d[d.block.isin(["paper", "grouped"])].groupby(["block", "law", "method", "scaled", "pick"]).agg(**a)))
