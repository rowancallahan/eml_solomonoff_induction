"""Same-draw table of the baselines (results/rand_base.jsonl) and v2 (part-1 rows, fbadc8b; mult_log root count corrected as in bench_rand.nroots)."""
import json, collections, numpy as np
import bench_rand as BR, rand_base as B
S = B.subset(); R = [json.loads(l) for l in open("results/rand_base.jsonl")]; M = collections.defaultdict(dict)
for r in R:
    if (r["suite"], r["seed"]) in {(q["suite"], q["seed"]) for q in S}: M[r["method"]][r["suite"], r["seed"]] = r
def v2(r):  # strict with the corrected root count; v2 seconds = every fit that was run (two when y > 0 under a normal / lognormal fit), an upper bound
    if r.get("status"): return dict(strict=False, numeric=False, secs=300)
    ex = r["fam"] == "mult_log" and r["rule_maxerr"] is not None and r["rule_maxerr"] < 1e-6 and r["rule_key"].startswith("exp: ") and r["rule_K"] <= BR.nroots(r["terms"], 1)
    return dict(strict=bool(r["rule_strict"] or ex), numeric=bool(r["rule_numeric"]), secs=(r["secs"] + r["rule_secs"]) if r["rule_noise"] != r["fit_noise"] else r["secs"] * (1 if r["fit_noise"] == "poisson" else 2))
V = {(r["suite"], r["seed"]): v2(r) for r in S}; M = {"v2": V, "v2 <= 60 s": {k: v if v["secs"] <= 60 else dict(strict=False, numeric=False) for k, v in V.items()}} | dict(M)
partial = {k: len(m) for k, m in M.items() if len(m) < len(S)}; M = {k: m for k, m in M.items() if k not in partial}; print("incomplete, left out:", partial)
def table(f):
    print("| " + f + " | n | " + " | ".join(M) + " |\n|" + "---|" * (len(M) + 2)); G = collections.defaultdict(list); [G[str(r[f])].append((r["suite"], r["seed"])) for r in S]
    for g, K in [*sorted(G.items()), ("all", list(V))]: print(f"| {g} | {len(K)} | " + " | ".join(f"{sum(m[k]['strict'] for k in K)} / {sum(m[k]['numeric'] for k in K)}" for m in M.values()) + " |")
    print()
if __name__ == "__main__":
    print("cells: strict / numeric (refit max error < 1%)\n"); [table(f) for f in ("fam", "noise_family", "snr", "N")]
    from scipy.stats import binomtest
    for n, m in M.items():
        if n[:2] != "v2": a, b = np.array([(V[k]["strict"], m[k]["strict"]) for k in V]).T; print(f"v2 only {(a & ~b).sum()}, {n} only {(b & ~a).sum()}, both {(a & b).sum()}, sign test p = {binomtest(int((a & ~b).sum()), int((a ^ b).sum())).pvalue:.2g}; median secs {np.median([r['secs'] for r in m.values()]):.0f}, max {max(r['secs'] for r in m.values()):.0f}")
    print("v2 median secs", np.median([v["secs"] for v in V.values()]), "over budget", sum(bool(r.get("status")) for r in S)); P = M.get("pysr", {}); print("PySR any Pareto member strict:", sum(r["front_strict"] for r in P.values()))
