"""Grade equations on the 360 laws with the auditor's code (checkout of grid-audit in GAUDIT), on our own test points: 2,000 uniform in the box .5-5, 2,000 in the extrapolation range 5-7.5 (the graded test used other points, not published).
usage: BLOCK= GAUDIT= python diag/score_law.py check N"""
import os, sys, json, numpy as np, sympy as sp
A = os.environ["GAUDIT"]; sys.path[:0] = [A + "/audit", A]; import new_law_run as N, new_laws as NL
D_ = os.environ["BLOCK"]; Z = np.load(f"{D_}/block.npz"); T = {m["seed"]: m for m in json.load(open(f"{D_}/block_truths.json"))}
def law(s):
    X, y = Z[f"{s}_X"], Z[f"{s}_y"]; rng = np.random.default_rng(s); Xt, Xe = rng.uniform(.5, 5, (2000, X.shape[1])), rng.uniform(5, 7.5, (2000, X.shape[1])); xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); f = sp.lambdify(xs, NL.sym(T[s]["truth"]), "numpy")
    return dict(meta=dict(seed=s, key=T[s]["key"]), truth=T[s]["truth"], X=X, y=y, Xt=Xt, ft=f(*Xt.T), Xe=Xe, fe=f(*Xe.T))
def grade(s, expr, method="ours"):
    D = law(s); xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", positive=True); e = N.parse(expr, method, xs); return N.errors(e, xs, D) | (N.right(e, xs, D) if e.free_symbols else dict(right=False, strict=False, skipped=False))
if __name__ == "__main__":
    G = [g for g in map(json.loads, open(f"{D_}/new_law_grades.jsonl")) if g["arm"] == "ours"][::360 // int(sys.argv[2])]; bad = 0
    for g in G:
        r = grade(g["seed"], g["expr"]); same = r["right"] == g["right"]; bad += not same
        if not same or abs(r["mse_in"] - g["mse_in"]) > .3 * g["mse_in"] + 1e-4 or abs(r["mse_ex"] - g["mse_ex"]) > .3 * g["mse_ex"] + 1e-3: print(g["seed"], {k: (g[k], r[k]) for k in ("right", "mse_in", "mse_ex")})
    print(len(G), "graded rows;", bad, "with another verdict")
