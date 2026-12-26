"""Rows of the side group for side_grade.py: arms as in family_side.py (sissopp = size by cross-validation, sissopp_bic = lowest BIC), without its environment, and one repaired reading.  usage: side_arms.py BLOCKDIR OUT.jsonl ROWS.jsonl .."""
import sys, json, numpy as np, sympy as sp, new_law_run as NR, family_grade as G
FIX = {(845005, "bms"): ("gamma(x28 + 1)", "Heaviside(x28, 0)*gamma(Abs(x28) + 1)")}  # BMS's fac is 0 below 0; read as gamma(z + 1) the equation had 103 times BMS's own training error
d, out, *files = sys.argv[1:]; R = [json.loads(l) for f in files for l in open(f)]; assert len({(r["seed"], r["method"]) for r in R}) == len(R) and {r["driver"] for r in R} == {"8e5e5b5c8d36ce95"}; Q = []
for r in R:
    if (k := (r["seed"], r["method"])) in FIX:
        a, b = FIX[k]; assert r["expr"].count(a) == 1; r["expr"] = r["expr"].replace(a, b); Z = np.load(f"{d}/{r['file']}"); X, y = Z[f"{r['seed']}_X"], Z[f"{r['seed']}_y"]; xs = G.syms(X.shape[1])
        assert abs(np.mean((sp.lambdify(xs, NR.parse(r["expr"], "", xs), ["numpy", "scipy"])(*X.T) - y) ** 2) / r["mse_train"] - 1) < 1e-9
    o = {q: r[q] for q in ("seed", "status", "secs", "host")}; Q.append(o | dict(arm=r["method"], expr=r["expr"]))
    if r["method"] == "sissopp": Q.append(o | dict(arm="sissopp_bic", expr=min(r["front"], key=lambda q: q["bic"])["expr"]))
open(out, "w").write("".join(json.dumps(q) + "\n" for q in Q)); print(len(Q), "rows")
