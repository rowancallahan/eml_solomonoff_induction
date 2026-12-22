"""Apply operon_pick (grid-audit 745e735) to stored Operon fronts: exact = MDL pick (headline), exact_bic = the driver's BIC pick, exact_len = N log mse + length log N.
Front members whose 17-decimal string does not reproduce the stored mse (e.g. 0.00000000000000000 * exp(41.9 * ...), a coefficient below 1e-17 times a huge term) cannot be
scored from text; they are dropped before the pick and counted in `dropped` (pick indices refer to the kept front).
usage: python grid_pick.py IN.jsonl > OUT.jsonl"""
import sys, json, numpy as np, sympy as sp
import pyoperon as op, grid_run as G, rand_base as B, operon_pick as OP
idx = {j[:2]: j[2] for j in G.jobs("new_forms")}
for r in map(json.loads, open(sys.argv[1])):
    assert r["suite"] == "new_forms" and r["status"] == "ok" and r["front"], r.get("status")
    D = G.data("new_forms", r["case"], r["seed"], idx[r["case"], r["seed"]]); ds, P, names = OP.problem(D["X"], D["y"]); dt = op.DispatchTable(); y = np.asarray(D["y"], float)
    fr = [m for m in r["front"] if abs(np.mean((np.asarray(op.Evaluate(dt, OP.parse(m["expr"], names), ds, P.TrainingRange), float) - y) ** 2) - m["mse"]) < 1e-3 * m["mse"] + 1e-9 * y.var()]  # = operon_pick's assert
    k = OP.pick(D["X"], D["y"], fr); loc = {f"X{j + 1}": v for j, v in enumerate(B.SYM(D["X"].shape[1]))}
    ex = lambda i: bool(G.check("new_forms", D, q)[0]) if (q := sp.sympify(fr[i]["expr"], locals=loc)).free_symbols else False
    print(json.dumps(r | dict(exact_bic=r["exact"], exact=ex(k["mdl"]), exact_len=ex(k["length"]), pick_mdl=k["mdl"], pick_len=k["length"], sd_mdl=k["sd"], dropped=len(r["front"]) - len(fr))), flush=True)
