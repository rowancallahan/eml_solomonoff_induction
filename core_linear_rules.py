"""The linear answer, reported as the ONE equation = MAP state (S, dense on / off) of the whole model (dense on: a coefficient on every input); side columns: averaged (posterior mean), and the inputs with P > 1/2 or P > 3/4.
usage: python core_linear_rules.py BASE.jsonl V2.jsonl|- NEW.jsonl [SEEDS_FROM SEEDS_TO: last digit of the seed]   sparse truths and dense truths separately; extra / missed terms and exact share next to v2, susieR, lasso"""
import sys, json, collections, numpy as np
rd = lambda f: {r["seed"]: r for r in map(json.loads, open(f))} if f != "-" else {}
B, V, N = map(rd, sys.argv[1:4]); lo, hi = map(int, sys.argv[4:6] or (0, 9)); S = [s for s in N if s in B and lo <= s % 10 <= hi]; BL = ["ols", "ridge", "lasso", "enet", "lasso_ols", "susie"]; cells = list(dict.fromkeys(N[s]["cell"] for s in S)); par = lambda c: {k: int(("_" + c).split("_" + k)[1].split("_")[0]) for k in ("n", "p", "s")}
kind = lambda c: "null" if par(c)["s"] == 0 else "dense" if par(c)["s"] == par(c)["p"] else "few (s <= 5)" if par(c)["s"] <= 5 else "many (s >= 10)"
M = {"ONE equation (MAP model)": lambda s: dict(N[s]["graph"], dense=N[s]["one_dense"]), "averaged": lambda s: N[s]["avg"], "P > 1/2": lambda s: N[s]["p50"], "P > 3/4": lambda s: N[s]["p75"], "v2": lambda s: V[s]["graph"], "susieR": lambda s: B[s]["susie"], "lasso": lambda s: B[s]["lasso"]}
if not V: M.pop("v2")
print("| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | terms | extra terms | missed terms | exact | empty | dense, terms when sparse |\n|---|---|---|---|---|---|---|---|---|---|")
for kd in ("few (s <= 5)", "few, p > n", "few, p <= n", "many (s >= 10)", "dense", "null", "near-copies", "AR .9"):
    C = [c for c in cells if kind(c) == kd or kd[:5] == "few, " and kind(c)[:3] == "few" and (par(c)["p"] > par(c)["n"]) == (kd == "few, p > n") or kd == "near-copies" and "xdup" in c or kd == "AR .9" and "xar.9" in c]
    for k, f in M.items():
        R, Y, T = [], [], []
        for c in C:
            I = [s for s in S if N[s]["cell"] == c and (not V or s in V)]; m = lambda g, q: np.mean([g(s)[q] for s in I])
            if not I: continue
            b = [x for x in BL if x in B[I[0]]]; R.append(m(f, "mae") / min(m(lambda s: B[s][x], "mae") for x in b)); Y.append(m(f, "maey") / min(m(lambda s: B[s][x], "maey") for x in b)); T += [(f(s)["fp"], f(s)["fn"], f(s)["exact"], par(c)["s"] - f(s)["fn"] + f(s)["fp"], f(s).get("dense", False)) for s in I]
        if R: R, Y, T = map(np.array, (R, Y, T)); print(f"| {kd} | {len(T)} | {k} | {np.exp(np.log(R).mean()):.3f} | {(R <= 1.1).sum()}/{len(R)} | {(Y <= 1.1).sum()}/{len(Y)} | {T[:, 3].mean():.1f} | {T[:, 0].mean():.2f} | {T[:, 1].mean():.2f} | {T[:, 2].mean():.0%} | {(T[:, 3] == 0).sum()} | {f'{T[:, 4].mean():.0%}, {T[T[:, 4] == 0, 3].mean():.1f}' if k[:3] == 'ONE' and (T[:, 4] == 0).any() else '100%' if k[:3] == 'ONE' else ''} |")
