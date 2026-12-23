"""Equation of a331ec8, then the dense state on its residuals: two forms, fixed before either was run here. both: always; both_ev: only if the dense state has more evidence than a constant on the residuals. Offline on stored fits.
usage: python dense_both.py family (sparse family; FAMILY_DIR) | block (dense block) | real"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, glob, collections, numpy as np; sys.path.append("audit"); from multiprocessing import get_context
def resid(X, r, Z):  # -> prediction of the dense state on residuals r, its lead over a constant
    import infer as I; from dense_check import dense
    if np.std(r) < 1e-9 * (1 + np.abs(r).max()): return np.zeros(len(Z)), 0.
    lev, q = dense(X, r, Z); return q, lev - I.Model(X, r).state(0, []).lev
def syn(a):
    r, fam = a; sys.path.insert(0, os.environ["FAMILY_DIR"]); np.seterr(all="ignore"); D = __import__(fam).draw(r["seed"]); ns = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos")}; v = D["ft"].var(); e = lambda p: min(1., float(np.mean((p - D["ft"]) ** 2) / v)) if np.isfinite(p).all() else 1.
    eq = lambda Z: np.broadcast_to(np.asarray(eval(r["expr"], {"__builtins__": {}}, ns | {f"x{j + 1}": Z[:, j] for j in range(Z.shape[1])}), float), len(Z)); q, g = resid(D["X"], D["y"] - eq(D["X"]), D["Xt"]); p = eq(D["Xt"]); return r["seed"], D["meta"]["cell"], dict(equation=e(p), dense=r["dense"], more=r["dense"] if r["z"] > 0 else e(p), both=e(p + q), both_ev=e(p + q * (g > 0)), used=float(g > 0))
def real(a):
    n, new, R = a; D = __import__("real_new" if new else "real_cv"); import real_cv as C; T = collections.Counter(); from dense_check import dense
    for r in R:
        X, y, Z, z = D.split(n, r["split"]); o = r["out"]["ours"]; p, f = np.array(o["pred"], float), np.array(o["fit"], float); b = float(((z - y.mean()) ** 2).sum()); s = lambda q: float(((q - z) ** 2).sum()) if np.isfinite(q).all() else b; q, g = resid(X, y - f, Z); lev, d = dense(X, y, Z)
        T.update(base=b, equation=s(p), dense=s(d), more=s(d) if lev > o["lp"] else s(p), both=s(p + q), both_ev=s(p + q * (g > 0)), used=b * (g > 0), ridge=s(C.ridge(X, y, 0)["ridge"][0](Z)))
    return n, json.load(open("results/real_tags.json")) and next((("wide, " if t["wide"] else "") + t["tag"]) for t in json.load(open("results/real_tags.json")) if t["set"] == n), {k: min(1., v / T["base"]) for k, v in T.items() if k != "base"}
def main(w):
    import posterior as P; c = lambda v: 1. if v is None else min(1., v)
    if w == "family": F, J = syn, [(dict(seed=r["seed"], expr=r["map_eq"], dense=r["dense"], z=r["gz"]), "family") for r in json.load(open("results/dense_family.json"))]
    if w == "block": F, J = syn, [(dict(seed=r["seed"], expr=r["expr"], dense=c(r["dense"][0]), z=r["dense_lev"] - r["logZ"]), "family_dense") for f in sorted(glob.glob("results/dense_block/*.jsonl")) for r in map(json.loads, open(f))]
    if w == "real":
        F, J = real, []
        for m, new in (("real_cv_report", False), ("real_new_report", True)):
            G = collections.defaultdict(list); [G[r["dataset"]].append(r) for r in __import__(m).rows() if r["method"] == "ours" and r["split"][0] == "f" and r["status"] == "ok"]; J += [(n, new, R) for n, R in G.items() if len(R) == 5]
    with get_context("spawn").Pool(3, maxtasksperchild=1 if w == "real" else None) as Q: E = Q.map(F, J, chunksize=1 if w == "real" else 5)
    json.dump(E, open(f"results/dense_both_{w}.json", "w")); K = list(E[0][2]); print("| part | sets | " + " | ".join(K) + " |\n|---|---|" + "---|" * len(K)); [print(f"| {g or 'all'} | {len(R)} | " + " | ".join(f"{np.mean([r[2][k] for r in R]):.3f}" for k in K) + " |") for g in [None, *sorted({r[1] for r in E})] for R in [[r for r in E if g in (None, r[1])]]]
    print("\n| gain over the equation | " + P.HEAD.replace("improvement", "median") + " |\n|---|---|---|---|---|---|"); [print(f"| {k} | " + P.show(P.error([r[2]["equation"] - r[2][k] for r in E]), "error", .8) + " |") for k in ("dense", "more", "both", "both_ev")]
    if w == "real": print(); [print(r[0], r[1], {k: round(v, 3) for k, v in r[2].items()}) for r in E]
if __name__ == "__main__": main(sys.argv[1])
