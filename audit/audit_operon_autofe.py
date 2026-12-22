"""Operon autofe rows that pass only the lenient rule: strict verdict of the pick by MDL at the estimated sd, MDL at the true sd, and the length rule. usage: cd grid-linear checkout; python audit_operon_autofe.py K/N"""
import os, sys, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, operon_pick as OP
k, n = map(int, sys.argv[1].split("/")); rows = {(r["case"], r["seed"]): r for r in A.show("grid-trig-operon", "grid_operon_autofe")}; bad = [(r["case"], r["seed"]) for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if (r["suite"], r["method"]) == ("autofe", "operon") and not r["strict"]]
for c, s in bad[k::n]:
    X, y, Xc, fc = A.data("autofe", c, s); f = rows[c, s]["front"]; q = OP.pick(X, y, f); ft = A.truth("autofe", c, s, X); xs = sp.symbols(f"x1:{X.shape[1] + 1}", real=True); sd = float(np.std(y - ft)); mse = [g["mse"] for g in f] if "mse" in f[0] else None
    def verdict(i): e = sp.sympify(f[i]["expr"].replace("^", "**"), locals={f"X{j + 1}": v for j, v in enumerate(xs)}); j = A.judge(e, xs, X, y, ft, Xc, fc); return dict(i=i, strict=bool(j["match"] and not j["junk"] and j["near"]), lenient=j["match"], used=sorted(map(str, e.free_symbols)), expr=str(e.evalf(3))[:110])
    print(json.dumps(dict(case=c, seed=s, N=len(y), sd_est=q["sd"], sd_true=sd, mdl=verdict(q["mdl"]), length=verdict(q["length"]))), flush=True)
