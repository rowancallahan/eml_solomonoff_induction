"""python paired_cmp.py OUT DIR_NAMES...: side-by-side runs (identity_paired.sh): identity against the first version and time ratios per group (median, p90 of the times; median of the per-run ratios)."""
import sys, json, glob, os, numpy as np
O, names = sys.argv[1], sys.argv[2:]; L = lambda d: {(int(os.path.basename(f)[:-5]), r["noise"]): r for f in glob.glob(f"{O}/{d}/*.json") for r in map(json.loads, open(f))}; D = [L(d) for d in names]; K = sorted(D[0]); assert all(set(d) == set(K) for d in D), [len(d) for d in D]
grp = lambda r: "p > 200" if r["p"] > 200 else "N = 10,000" if r["N"] >= 10_000 else "products" if r["suite"] in ("autofe", "odd") else "rest"
for n, d in zip(names[1:], D[1:]): print(n, "| runs", len(K), "| other equation or lp off by > 1e-6:", sum(d[k]["key"] != D[0][k]["key"] or abs(d[k]["lp"] - D[0][k]["lp"]) > 1e-6 for k in K), "| other number of fits:", sum(d[k]["fits"] != D[0][k]["fits"] for k in K))
for g in ("p > 200", "N = 10,000", "products", "rest", "all"):
    kk = [k for k in K if g in ("all", grp(D[0][k]))]; T = [np.array([d[k]["secs"] for k in kk]) for d in D]
    print("%-11s n %2d | median s " % (g, len(kk)) + " -> ".join("%6.1f" % np.median(t) for t in T) + " | p90 " + " -> ".join("%6.1f" % np.quantile(t, .9) for t in T) + " | median ratio to the first " + " ".join("%.2f" % np.median(t / T[0]) for t in T[1:]) + " | to the one before " + " ".join("%.2f" % np.median(b / a) for a, b in zip(T, T[1:])))
