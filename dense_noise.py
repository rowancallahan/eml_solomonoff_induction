"""The dense state under BOTH noise models of the equation: normal, and lognormal where y > 0 (class Linear on ln y, density of y, prediction exp). Rule unchanged: the state with the highest evidence answers. Second variant of the dense hypothesis; found on ames_housing. Offline on stored fits. usage: python dense_noise.py -> results/dense_noise.json and the table"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, collections, numpy as np; sys.path.append("audit"); from multiprocessing import get_context
def job(a):
    n, new, R = a; np.seterr(all="ignore"); D = __import__("real_new" if new else "real_cv"); from dense_check import dense; T = collections.Counter(); G = []
    for r in R:
        X, y, Z, z = D.split(n, r["split"]); o = r["out"]["ours"]; b = float(((z - y.mean()) ** 2).sum()); s = lambda p: float(((p - z) ** 2).sum()) if np.isfinite(p).all() else b; l0, p0 = dense(X, y, Z); e, d = s(np.array(o["pred"], float)), s(p0); l1, d1 = -np.inf, b
        if y.min() > 0: l1, p1 = dense(X, np.log(y), Z); l1 -= np.log(y).sum(); d1 = s(np.exp(p1))
        L = [o["lp"], l0, l1]; T.update(base=b, equation=e, more=[e, d][int(l0 > o["lp"])], more2=[e, d, d1][int(np.argmax(L))], dense=d, dense2=d1 if l1 > l0 else d); G.append([float(v) for v in L])
    return n, {k: min(1., v / T["base"]) for k, v in T.items() if k != "base"}, G
if __name__ == "__main__":
    import posterior as P; from real_table import SIM; J = []
    for m, new in (("real_cv_report", False), ("real_new_report", True)):
        G = collections.defaultdict(list); [G[r["dataset"]].append(r) for r in __import__(m).rows() if r["method"] == "ours" and r["split"][0] == "f" and r["status"] == "ok"]; J += [(n, new, R) for n, R in G.items() if len(R) == 5]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as Q: E = Q.map(job, J, chunksize=1)
    json.dump(E, open("results/dense_noise.json", "w")); W = {t["set"]: t["wide"] for t in json.load(open("results/real_tags.json"))}; parts = [("all", E), ("measured", [e for e in E if e[0] not in SIM]), ("measured, wide", [e for e in E if e[0] not in SIM and W[e[0]]]), ("measured, not wide", [e for e in E if e[0] not in SIM and not W[e[0]]]), ("simulated", [e for e in E if e[0] in SIM])]; K = list(E[0][1])
    print("| sets | " + " | ".join(K) + " |\n|---|" + "---|" * len(K)); [print(f"| {t} ({len(Q)}) | " + " | ".join(f"{np.mean([e[1][k] for e in Q]):.3f}" for k in K) + " |") for t, Q in parts]
    print("\n| sets | gain | " + P.HEAD.replace("improvement", "median") + " |\n|" + "---|" * 7); [print(f"| {t} ({len(Q)}) | more2 over {b} | " + P.show(P.error([e[1][b] - e[1]["more2"] for e in Q]), "error", .8) + " |") for t, Q in parts for b in ("equation", "more")]
    print("\nsets that change:"); [print(n, {k: round(v, 3) for k, v in e.items()}, "folds won by equation / dense / dense log:", [int(sum(int(np.argmax(g)) == i for g in G)) for i in range(3)], "lead of dense log over the equation:", [round(g[2] - g[0]) if np.isfinite(g[2]) else None for g in G]) for n, e, G in E if abs(e["more2"] - e["more"]) > 1e-4]
