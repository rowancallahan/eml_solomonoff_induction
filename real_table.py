"""One scale for all real development sets (the auditor's): squared error over all held-out rows of the five folds / that of the training means; a failed or non-finite fold counts as its mean; capped at 1 per set. Differences by audit/posterior.py (data sets are the unit).
usage: python real_table.py [old|new|more|all] [METHOD ..]  -> table, then the cells wide x sparse / dense of results/real_tags.json, then every set; env NEED=METHOD: only the sets where that method is complete. `dense_or`: the graph or the dense linear state, whichever has the higher evidence (dense_check.py)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, glob, collections, numpy as np; from multiprocessing import get_context; sys.path.append("audit")
PARTS = dict(operon=("operon_length", "operon_bic", "operon_mdl"), pysr=("pysr", "pysr_pick"), susier=("susier", "susier_all"), boom=("boom", "boom_all"))
SIM = set("ctr23_grid_stability ctr23_kin8nm ctr23_naval_propulsion_plant ctr23_pumadyn32nh ctr23_energy_efficiency pmlb_631_fri_c1_500_5 pmlb_609_fri_c0_1000_5 pmlb_225_puma8NH pmlb_215_2dplanes pmlb_1201_BNG_breastTumor".split())  # older sets whose rows come from a simulator or a generator: reported apart
def job(a):
    n, new, R = a; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if new == 2 else {}; D = __import__("real_new" if new else "real_cv"); from dense_check import dense; A, B = collections.defaultdict(dict), {}; late = 0
    for f in range(5):
        X, y, Z, z = D.split(n, f"f{f}"); b = B[f] = float(((z - y.mean()) ** 2).sum()); s = lambda p: float(((p - z) ** 2).sum()) if np.isfinite(p).all() else b
        for r in R:
            if r["split"] == f"f{f}":
                for m in PARTS.get(r["method"], (r["method"],)): A[m][f] = s(np.array(r["out"][m]["pred"], float)) if r["status"] == "ok" else b
                if r["method"] == "ours" and r["status"] == "ok": lev, q = dense(X, y, Z); win = lev > r["out"]["ours"]["lp"]; A["dense_or"][f] = s(q) if win else A["ours"][f]; A["dense"][f] = s(q); late += win
    return n, {m: sum(v.values()) / sum(B.values()) for m, v in A.items() if len(v) == 5}, late
def main(which="all", *only):
    import posterior as P; J = []
    for d, new in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):  # real_more: the 64 added sets
        if which not in ("all", ("old", "new", "more")[new]): continue
        G = collections.defaultdict(dict); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"results/{d}/*.jsonl") + glob.glob(f"results/{d}/live/[tu].jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        for r in (r for f in fs for r in map(json.loads, open(f))):
            if r["split"][0] == "f": G[r["dataset"]].setdefault((r["split"], r["method"]), r)
        J += [(n, new, list(v.values())) for n, v in G.items() if ("f4", "ours") in v]
    with get_context("spawn").Pool(2, maxtasksperchild=1) as Q: E = Q.map(job, J, chunksize=1)
    T = {r["set"]: r for f in ("results/real_tags.json", "results/real_tags_more.json") for r in json.load(open(f))}; W = {n: w for n, _, w in E}; E = {n: {m: min(1., v) for m, v in e.items()} | {"_raw": e} for n, e, _ in E if os.environ.get("NEED", "ours") in e}; M = [m for m in dict.fromkeys(m for e in E.values() for m in e) if m != "_raw" and all(m in e for e in E.values()) and (not only or m in only)]
    print("not complete, left out:", sorted({m for e in E.values() for m in e} - set(M) - {"_raw"}))
    def table(N):
        print("| method | error | sets worse than the mean | gain of ours over it: " + P.HEAD.replace("improvement", "median") + " |\n|---|---|---|---|---|---|---|---|")
        for m in sorted(M, key=lambda m: np.mean([E[n][m] for n in N])):
            d = np.array([E[n][m] - E[n]["ours"] for n in N]); print(f"| {m} | {np.mean([E[n][m] for n in N]):.3f} | {sum(E[n]['_raw'][m] > 1 for n in N)} | " + (P.show(P.error(d), "error", .8) if m != "ours" and len(N) >= 5 else " | | | | ") + " |")
    print(f"\n### {len(E)} sets\n"); table(list(E))
    print("\n### Mean error by cell (sets)\n"); cells = [(w, t) for w in (True, False) for t in ("sparse", "dense", "unclear", "nls")]; C = {c: [n for n in E if (T[n]["wide"], T[n]["tag"]) == c] for c in cells}; cells = [c for c in cells if C[c]]
    print("| method | " + " | ".join(f"{'wide' if w else 'not wide'}, {t} ({len(C[w, t])})" for w, t in cells) + " |\n|---|" + "---|" * len(cells)); [print(f"| {m} | " + " | ".join(f"{np.mean([E[n][m] for n in C[c]]):.3f}" for c in cells) + " |") for m in sorted(M, key=lambda m: np.mean([e[m] for e in E.values()]))]
    print("\n### Gain of the equation (ours) and of more evidence (dense_or) over the others\n\n| sets | ours | other | " + P.HEAD.replace("improvement", "median") + " |\n|---|---|---|---|---|---|---|---|"); parts = [("all", list(E)), ("measured", [n for n in E if n not in SIM]), ("measured, wide", [n for n in E if n not in SIM and T[n]["wide"]]), ("measured, not wide", [n for n in E if n not in SIM and not T[n]["wide"]]), ("simulated", [n for n in E if n in SIM])]; import real_more_data as Q; parts += [("added, all", [n for n in E if n in Q.MORE]), ("added, not wide", [n for n in E if n in Q.MORE and not T[n]["wide"]]), ("added, folds by object", [n for n in E if n in Q.MORE and Q.MORE[n]["objects"]]), ("added, random folds", [n for n in E if n in Q.MORE and not Q.MORE[n]["objects"]])]; parts = [q for q in parts if q[1]]
    print("| - | " + " | ".join(f"{t}: {k} {np.mean([E[n][k] for n in N]):.3f}" for t, N in parts for k in ("ours", "dense_or")) + " |")
    [print(f"| {t} ({len(N)}) | {a} | {b} | " + P.show(P.error([E[n][b] - E[n][a] for n in N]), "error", .8) + " |") for t, N in parts for a in ("ours", "dense_or") for b in ("ridge", "lasso", "gbm", "operon_mdl", "pysr_pick", "tabpfn") if b in M and len(N) >= 5]
    print("\n### Every set (error; dense wins n of 5 folds)\n\n| set | cell | dense wins | " + " | ".join(M) + " |\n|---|---|---|" + "---|" * len(M)); [print(f"| {n} | {'wide, ' if T[n]['wide'] else ''}{T[n]['tag']} | {W[n]} | " + " | ".join(f"{E[n]['_raw'][m]:.3g}" for m in M) + " |") for n in sorted(E, key=lambda n: (not T[n]["wide"], T[n]["tag"], n))]
if __name__ == "__main__": main(*sys.argv[1:])
