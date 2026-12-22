"""python icept_report.py -> the table of the intercept trial from results/icept_test.jsonl (paired: both answers come from the same fit)."""
import json, collections as C, numpy as np
R = [json.loads(l) for l in open("results/icept_test.jsonl")]; ok = [r for r in R if r["status"] == "ok"]; med = lambda v: float(np.median(v)) if len(v) else float("nan"); mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
print(len(R), "rows;", dict(C.Counter((r["suite"], r["status"][:7]) for r in R)))
def line(name, Q):
    f, t = [r["free"] for r in Q], [r["test"] for r in Q]; print(f"{name:44s} n {len(Q):3d} | right {sum(a['right'] for a in f):3d} -> {sum(a['right'] for a in t):3d} | intercept reported {sum(a['icept'] for a in f):3d} -> {sum(a['icept'] for a in t):3d}", end=" | ")
    for k in ("mse_in", "mae_in", "mse_ex", "mae_ex"): print(k, f"median {med([a[k] for a in f]):.3g} -> {med([a[k] for a in t]):.3g}, mean {mean([a[k] for a in f]):.3g} -> {mean([a[k] for a in t]):.3g}", end="; ")
    ch = [r for r in Q if not r["test"]["icept"] and r["free"]["icept"]]; print("| among changed: median ratio free/test", *[f"{k} {med([r['free'][k] / max(r['test'][k], 1e-300) for r in ch]):.3g}" for k in ("mse_in", "mae_in", "mse_ex", "mae_ex")], "; test better/worse (mse_in)", sum(r["test"]["mse_in"] < r["free"]["mse_in"] for r in ch), sum(r["test"]["mse_in"] > r["free"]["mse_in"] for r in ch), "(mse_ex)", sum(r["test"]["mse_ex"] < r["free"]["mse_ex"] for r in ch), sum(r["test"]["mse_ex"] > r["free"]["mse_ex"] for r in ch))
el = [r for r in ok if not r["top"] and r["rule_noise"] != "poisson"]
line("all ok rows", ok); line("eligible (additive output, not Poisson)", el); line("not eligible (exp output or Poisson)", [r for r in ok if r not in el])
for s in ("classic", "random"): line("  " + s, [r for r in ok if r["suite"] == s])
for n in ("normal", "lognormal"): line("  eligible, fitted " + n, [r for r in el if r["rule_noise"] == n])
rt = [r for r in el if r["free"]["right"]]
for n, Q in (("right eq., truth WITHOUT intercept", [r for r in rt if not r["truth_icept"]]), ("right eq., truth WITH intercept", [r for r in rt if r["truth_icept"]]), ("eligible, free answer not right", [r for r in el if not r["free"]["right"]])):
    line(n, Q)
    for z in ("normal", "lognormal"): line("    fitted " + z, [r for r in Q if r["rule_noise"] == z])
Q = [r for r in rt if r["truth_icept"] and "t2" in r]; print("truth with intercept, |t| of the fitted intercept:", sorted(round(float(np.sqrt(max(r["t2"], 0))), 1) for r in Q)[:40])
for lo, hi in ((0, 2), (2, 3), (3, 5), (5, 1e9)):
    q = [r for r in Q if lo <= np.sqrt(max(r["t2"], 0)) < hi]; d = [r for r in q if not r["test"]["icept"]]
    print(f"  |t| in [{lo}, {hi}): {len(q)} runs, intercept dropped on {len(d)}; mse_ex ratio test/free on dropped: {[round(r['test']['mse_ex'] / max(r['free']['mse_ex'], 1e-300), 2) for r in d]}")
print("lost right:", [(r["suite"], r["case"][:30], r["seed"], r["rule_noise"], round(r.get("t2", -1), 1), r["free"]["expr"][:60]) for r in ok if r["free"]["right"] and not r["test"]["right"]])
print("gained right:", [(r["suite"], r["case"][:30], r["seed"]) for r in ok if r["test"]["right"] and not r["free"]["right"]])
