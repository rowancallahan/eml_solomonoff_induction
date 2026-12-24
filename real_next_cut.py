"""New minus old equation by number of training rows, descriptive, from the stored rows (notes/real_next.md). usage: python real_next_cut.py (env as real_next.py report)"""
import sys; sys.argv[1:] = ["report"]
import real_next as N, json, glob, csv, collections, os, numpy as np
from multiprocessing import get_context
if __name__ == "__main__":
    sys.path.append("audit"); import posterior as P
    R = [json.loads(l) for f in glob.glob("results/real_next/*.jsonl") for l in open(f)]; assert len(R) == 515
    n = {s: np.mean([r["n"] for r in R if r["dataset"] == s]) for s in N.sets()}; full = collections.Counter(r["dataset"] for r in R if r["secs_raw"] / r["host_factor"] > .9 * 120)
    with get_context("spawn").Pool(3) as Q: J = Q.map(N.job, N.sets()); new = {j[0]: min(1., j[1]["equation"][0]) for j in J}; W = {j[0]: j[4] for j in J}
    G = collections.defaultdict(list); [G[r["set"]].append(r) for r in csv.DictReader(open("results/real_runs.csv")) if r["method"] == "ours" and r["set"] in new]
    base = {}; [base.setdefault((r["set"], r["fold"]), float(r["mse"]) / float(r["rel_mse"])) for r in csv.DictReader(open("results/real_runs.csv")) if r["mse"] and r["rel_mse"] and float(r["rel_mse"])]
    old = {s: min(1., sum(W[s][f"f{r['fold']}"] * (float(r["mse"]) if r["mse"] else base[s, r["fold"]]) for r in G[s]) / sum(W[s][f"f{r['fold']}"] * base[s, r["fold"]] for r in G[s])) for s in new}; d = {s: old[s] - new[s] for s in new}
    print("check, all:", round(np.mean(list(d.values())), 4)); print("| training rows | sets | old | new | fits at the limit | sets better / worse by > .02 | " + P.HEAD + " |")
    for a, b in ((0, 500), (500, 1000), (1000, 1e9)):
        T = [s for s in d if a < n[s] <= b]; v = np.array([d[s] for s in T]); print(f"| {a} to {b:.0f} | {len(T)} | {np.mean([old[s] for s in T]):.3f} | {np.mean([new[s] for s in T]):.3f} | {sum(full[s] for s in T)} of {5 * len(T)} | {(v > .02).sum()} / {(v < -.02).sum()} | " + P.show(P.error(v), "error", .8) + " |")
    print("worse by > .02:", [(s, round(d[s], 3), f"n {n[s]:.0f}", f"{full[s]} of 5 at the limit") for s in sorted(d, key=d.get) if d[s] < -.02])
    print("max secs / host factor", max(r["secs_raw"] / r["host_factor"] for r in R), "n range", min(n.values()), max(n.values()))
