"""core_poly sets 720,108-720,215 (DEVELOPMENT data): final1 against the rows stored on branch core-poly. usage: CORE_DIR=<checkout of core-poly> python core_grid.py -> results/grid_mae_core.jsonl, notes/core_mae_tables.md
Same errors as notes/grid_mae.md (relative to the training median, capped at 1, failure = 1); 90% interval resampling the data sets. final1 is recomputed from its structure and constants, Operon's default pick from the stored front."""
import os, sys, json, numpy as np, operon_pick as OP, grid_mae as GM, bench_unified as U, graph_eml as G, rand_diag as RD
sys.path.append(os.environ["CORE_DIR"]); import core_poly as C
np.seterr(all="ignore"); S = range(720_108, 720_216); K = ("mae_in", "mae_ex", "mse_in", "mse_ex"); D = {k: C.data(k) for k in S}; R = {}
def err(f, k):
    d, med, o = D[k], np.median(D[k]["y"]), {}
    for c, X, t in (("in", "Xt", "ft"), ("ex", "Xe", "fe")): e = np.broadcast_to(f(d[X]), len(d[t])) - d[t]; b = med - d[t]; o |= {"mae_" + c: np.abs(e).mean() / np.abs(b).mean(), "mse_" + c: (e ** 2).mean() / (b ** 2).mean()}
    return {q: float(v) if np.isfinite(v) else 1. for q, v in o.items()}
def put(m, k, r, e): bad = r["status"] not in ("ok", "check_timeout"); R[m, k] = dict(seed=k, method=m, status=r["status"], exact=bool(r["exact"]), secs=r["secs"]) | {q: 1. if bad else e[q] for q in K}
for r in GM.final1():
    if r["suite"] != "core": continue
    k = r["seed"]; m = G.Model(D[k]["X"], D[k]["y"], r["rule_noise"]); m.Pf = D[k]["X"][:48]; top, T = RD.parse(r["key"]); st = m.state(top, [(t, None) for t in T]); assert U.key(st) == r["key"] and len(st.v) == len(r["constants"]); st.v = np.array(r["constants"])
    e = err(lambda Z: U.pred(st, Z), k); assert all(abs(e[q] - r[q]) < 1e-6 * r[q] + 1e-12 for q in K), (k, e, r); put(r["method"], k, r, e)
for m, f in dict(pysr="rival_pysr", bms="rival_bms", operon="rival_operon", lasso2="rival_lasso2", susier2="rival_susier2", v2_units_factors="arm_units_factors").items():
    for r in GM.J("origin/core-poly", f"core_{f}.jsonl"):
        k = r["seed"]; late = m[:2] == "v2" and r["secs"] > 138; put(m, k, r | (dict(status="late", exact=False) if late else {}), r)  # over 120 s + 15%: failed, as in core_report.py
        if m == "pysr": put("pysr_pick", k, r | dict(status=r["status_pick"], exact=r["exact_pick"]), {q: r[q + "_pick"] for q in K})
        if m == "operon":
            F = r["front"]; i = OP.pick(D[k]["X"], D[k]["y"], F, 1.)["mdl"]; g = lambda e: GM.formula(e.replace("^", "**").replace("X", "x"), "x1"); e = err(g(F[r["pick"]]["expr"]), k); assert all(abs(e[q] - r[q + "_model"]) < 1e-3 * r[q + "_model"] + 1e-6 for q in K), (k, e, r)
            put("operon_default", k, r | dict(exact=r["exact"] if i == r["pick"] else False), err(g(F[i]["expr"]), k)); R["operon_default", k]["exact"] = r["exact"] if i == r["pick"] else None  # the runner judged only its own pick
M = list(dict.fromkeys(m for m, _ in R)); assert len(R) == len(M) * 108; open("results/grid_mae_core.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R.values()))
V = {m: np.array([[min(1., R[m, k][q]) for q in K] for k in S]) for m in M}; W = np.random.default_rng(0).integers(108, size=(4000, 108)); ex = lambda m: [R[m, k]["exact"] for k in S]
out = ["core_poly 720,108-720,215, 108 sets, development data. `python core_grid.py`\n", "| method | exact | failed | MAE in: median, mean | MAE ex | MSE in | MSE ex |", "|" + "---|" * 7] + [f"| {m} | {'?' if None in ex(m) else sum(ex(m))} | {sum(R[m, k]['status'] not in ('ok', 'check_timeout') for k in S)} | " + " | ".join(f"{np.median(v):.2g}, {v.mean():.3f}" for v in V[m].T) + " |" for m in M]
for a in ("final1", "final1_ic"):
    out += [f"\n| {a} minus | MAE in | MAE ex | MSE in | MSE ex |", "|" + "---|" * 5]
    for m in M:
        if m != a: d = V[a] - V[m]; b = np.quantile(d[W].mean(1), (.05, .95), axis=0); out.append(f"| {m} | " + " | ".join(f"{x:+.3f} [{l:+.3f}, {h:+.3f}]" for x, l, h in zip(d.mean(0), *b)) + " |")
open("notes/core_mae_tables.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
