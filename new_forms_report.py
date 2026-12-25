"""New forms vs the classic list under the same conditions; fair added term. Rows: results/rand_like.jsonl (cells new_forms, fair_term), results/v2_classic.jsonl. v2: domain rule, strict."""
import json, collections, numpy as np
import new_forms as NF, bench_classic as BC, graph_eml as G, rand_diag as D
rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; L, V = rd("rand_like"), rd("v2_classic"); fixed = {(r["target"], r["lvl"], r["seed"]): r["rule_recovered"] for r in V}
bt = lambda n, p: min(float(G.bits([G.canon(r) for r in R], p, G.SHARE)) + 2 * t + len(R) + 1 for t, R in D.truths([n], "law")); per = lambda S: collections.Counter(n for n, *_, ok in S if ok)
rng = np.random.default_rng(0)
def ci(c, names): f = np.array([c[n] for n in names]) / 6; b = rng.choice(f, (10000, len(f))).mean(1); return f"{f.mean():.0%} [{np.quantile(b, .025):.0%}, {np.quantile(b, .975):.0%}]"  # bootstrap over forms, not runs
new = [(NF_n, r.get("lvl"), r["rule_strict"]) for r in L if r["cell"] == "new_forms" for NF_n in [list(NF.NEW)[r["index"] // 6]]]; new = [(n, BC.LVL[r["index"] % 6 // 3], ok) for (n, _, ok), r in zip(new, [r for r in L if r["cell"] == "new_forms"])]
old = [(r["target"], r["lvl"], r["rule_recovered"]) for r in V]; P = {**{n: len(v[1]) for n, v in NF.NEW.items()}, **{n: len(v[2]) for n, v in BC.T.items()}}; B = {n: bt(n, p) for n, p in P.items()}
print("| | classic list | new forms |\n|---|---|---|"); fr = lambda S: f"{sum(s[2] for s in S)}/{len(S)}"
row = lambda t, g: print(f"| {t} | {fr([s for s in old if g(s)])} | {fr([s for s in new if g(s)])} |")
row("all", lambda s: True); print(f"| per form, 95% bootstrap over forms | {ci(per(old), BC.T)} | {ci(per(new), NF.NEW)} |"); [row(f"{l:.0%} noise", lambda s: s[1] == l) for l in BC.LVL]; [row(f"{p} inputs", lambda s: P[s[0]] == p) for p in (1, 2, 3, 4)]
[row(f"truth bits {a}-{b}", lambda s: a <= B[s[0]] < b) for a, b in ((0, 15), (15, 20), (20, 25), (25, 30), (30, 50))]; c = per(new); print("\nnew forms not 6/6:", {n: f"{c[n]}/6" for n in NF.NEW if c[n] < 6}); print("classic not 6/6:", {n[:14]: f"{per(old)[n]}/6" for n in BC.T if per(old)[n] < 6})
from scipy.stats import permutation_test
print("permutation test over forms: p =", round(permutation_test(([c[n] for n in NF.NEW], [per(old)[n] for n in BC.T]), lambda x, y: np.mean(x) - np.mean(y), n_resamples=20000, rng=0).pvalue, 3))
F = [r for r in L if r["cell"] == "fair_term"]; N = list(BC.T)
if F: a, b = np.array([(fixed[N[r["index"] // 3], .05, r["index"] % 3], r["rule_strict"]) for r in F]).T; print(f"\nfair added term, n = {len(F)}: without {a.sum()}, with {b.sum()}, only without {(a & ~b).sum()}, only with {(b & ~a).sum()}; over budget", sum("status" in r for r in F))
