"""Tables for notes/rand_bench.md from results/rand_rand.jsonl and results/rand_classic.jsonl. Recovery = domain-rule fit (rule_*)."""
import json, collections, numpy as np
R = {s: [json.loads(l) for l in open(f"results/rand_{s}.jsonl")] for s in ("rand", "classic")}
MIS = ("t3", "nb2", "nb10", "gamma5")
f = lambda rs, k: f"{sum(bool(r[k]) for r in rs)}/{len(rs)}"
med = lambda v: f"{np.median(v):.2f}" if len(v := [x for x in v if x is not None]) else "-"
def tab(title, rs, by):
    G = collections.defaultdict(list); [G[by(r)].append(r) for r in rs]
    print(f"\n| {title} | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |\n|" + "---|" * 12)
    for k in sorted(G, key=str):
        g = G[k]; L, Q = [r["lasso"] for r in g], [r["lasso_pairs"] for r in g]
        print(f"| {k} | {len(g)} | {f(g, 'rule_strict')} | {f(g, 'rule_numeric')} | {f(L, 'strict')} | {f(L, 'numeric')} | {f(Q, 'strict')} | {f(Q, 'numeric')} | {med(r['rule_r2_in'] for r in g)} | {med(r['rule_r2_ex'] for r in g)} | {med(x['r2_ex'] for x in L)} | {med(r['rule_secs'] for r in g)} |")
A = R["rand"] + R["classic"]
tab("suite", A, lambda r: r["suite"]); tab("fitted family (well- vs misspecified)", A, lambda r: "misspecified (t3 / NB / Gamma)" if r["noise_family"] in MIS else "v2 family")
tab("function family", R["rand"], lambda r: r["fam"]); tab("noise family", A, lambda r: r["noise_family"]); tab("SNR", A, lambda r: r["snr"]); tab("N", A, lambda r: r["N"]); tab("p", A, lambda r: "<=3" if r["p"] <= 3 else "4-11" if r["p"] <= 11 else r["p"])
tab("odd-term type (lin_odd / rational / periodic)", [r for r in R["rand"] if r["odd"]], lambda r: "+".join(sorted(r["odd"])))
print("\nfunction family x noise family (v2 strict, rule)\n\n| family | " + " | ".join(n := sorted({r["noise_family"] for r in A})) + " |\n|" + "---|" * (len(n) + 1))
for fam in sorted({r["fam"] for r in A}): print(f"| {fam} | " + " | ".join(f([r for r in A if r["fam"] == fam and r["noise_family"] == x], "rule_strict") if any(r["fam"] == fam and r["noise_family"] == x for r in A) else "-" for x in n) + " |")
print("\ndomain rule pick by noise family:", {k: dict(collections.Counter(r["rule_noise"] for r in A if r["noise_family"] == k)) for k in n})
print("coefficient rel. error (strict runs, median):", med(r["rule_coef_relerr"] for r in A), "| generating-noise fit strict:", f(A, "strict"))
