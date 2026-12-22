"""python identity_cmp.py REF_DIR NEW_DIR: same equation, lp within 1e-6 and same number of fits per (set, noise model); times before / after by group (median, p90, sum)."""
import sys, json, numpy as np
L = lambda d: {(i, r["noise"]): r for i in range(1, 68) for r in map(json.loads, open(f"{d}/{i}.json"))}; A, B = L(sys.argv[1]), L(sys.argv[2]); assert A.keys() == B.keys() and len(A) > 65, (len(A), len(B))
bad = [(k, A[k]["key"][:60], B[k]["key"][:60], A[k]["lp"], B[k]["lp"], A[k]["fits"], B[k]["fits"]) for k in A if A[k]["key"] != B[k]["key"] or abs(A[k]["lp"] - B[k]["lp"]) > 1e-6]
grp = lambda r: "p > 200" if r["p"] > 200 else "N = 10,000" if r["N"] >= 10_000 else "products" if r["suite"] in ("autofe", "odd") else "rest"
print("runs", len(A), "| differ", len(bad), "| fits differ", sum(A[k]["fits"] != B[k]["fits"] for k in A), "| max |d lp|", max(abs(A[k]["lp"] - B[k]["lp"]) for k in A))
for b in bad: print("  DIFF", *b)
for g in ("p > 200", "N = 10,000", "products", "rest", "all"):
    K = [k for k in A if g in ("all", grp(A[k]))]
    if K: a, b = (np.array([D[k]["secs"] for k in K]) for D in (A, B)); print("%-11s n %3d | median %6.1f -> %6.1f | p90 %6.1f -> %6.1f | sum %7.0f -> %7.0f | median ratio %.2f" % (g, len(K), np.median(a), np.median(b), np.quantile(a, .9), np.quantile(b, .9), a.sum(), b.sum(), np.median(b / a)))
