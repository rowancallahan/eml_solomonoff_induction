"""Posterior of the improvement over VaSST on the blocks few, laws, wide (audit/posterior.py, flat prior, 95% interval, amounts .01 and 3 points).   GA=.. python vasst_intervals.py OURS_GRADED VASST_GRADED.."""
import os, sys, json; sys.path.insert(0, os.environ["GA"] + "/audit"); import posterior as P
J = lambda *F: [json.loads(l) for f in F for l in open(f)]; K = lambda r: (r["block"], str(r["key"])); O = {K(r): r for r in J(sys.argv[1])}; G = {}
for r in J(*sys.argv[2:]): G.setdefault((r["block"], r["method"], r["scaled"], r["pick"]), []).append(r)
print("ours minus VaSST | block | arm | scaled | pick | sets | measure |", P.HEAD)
for k, R in sorted(G.items()):
    if k[0] in ("few", "laws", "wide") and k[3] != "lmpse":
        q = [O[K(r)] for r in R]; h = " | ".join(map(str, k)) + f" | {len(R)}"; print(h, "| error |", P.show(P.error([min(1, r["mse_in"]) - min(1, o["mse_in"]) for r, o in zip(R, q)]), "error")); print(h, "| main |", P.show(P.rate([o["main"] for o in q], [r["main"] for r in R]), "rate"))
