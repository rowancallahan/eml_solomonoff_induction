"""What a sparse + dense model could gain on the dense block: equation, dense, more evidence, and a cheap stand-in for the joint model of notes/dense_remainder.md: the equation found by a331ec8 plus the dense state fitted to its residuals (sequential, so a pessimistic stand-in); best = the auditor's floor_bayes (knows forms and variances). env FAMILY_DIR, FAMILY=family_dense. usage: python dense_left.py"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, glob, numpy as np; sys.path[:0] = [os.environ["FAMILY_DIR"], "audit"]; import family_dense as F, family_floor as L; from dense_check import dense; from multiprocessing import Pool
def job(r):
    np.seterr(all="ignore"); D = F.draw(r["seed"]); e = lambda p: min(1., float(np.mean((p - D["ft"]) ** 2) / D["ft"].var())) if np.isfinite(p).all() else 1.; ns = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos")}
    eq = lambda Z: np.broadcast_to(np.asarray(eval(r["expr"], {"__builtins__": {}}, ns | {f"x{j + 1}": Z[:, j] for j in range(Z.shape[1])}), float), len(Z)); assert abs(e(eq(D["Xt"])) - min(1., 1. if r["ours"][0] is None else r["ours"][0])) < .01, r["seed"]  # expr has rounded constants (bench_suites.equation)
    lev, q = dense(D["X"], D["y"] - eq(D["X"]), D["Xt"]); return dict(seed=r["seed"], cell=r["cell"], eq=e(eq(D["Xt"])), dense=min(1., r["dense"][0]), both=e(eq(D["Xt"]) + q), z=r["dense_lev"] - r["logZ"], best=e(L.bayes(D)["Xt"]), ridge=min(1., r["ridge"][0]), lasso=min(1., r["lasso"][0]))
if __name__ == "__main__":
    J = [json.loads(l) for f in sorted(glob.glob("results/dense_block/*.jsonl")) for l in open(f)]
    with Pool(2) as P: R = P.map(job, J, chunksize=2)
    json.dump(R, open("results/dense_left.json", "w")); K = ("eq", "dense", "more", "both", "ridge", "lasso", "best"); print("| cell | sets | equation | dense | more evidence | equation + dense on its residual | ridge | lasso | best possible |\n|---|---|---|---|---|---|---|---|---|")
    for r in R: r["more"] = r["dense"] if r["z"] > 0 else r["eq"]
    for c in ("DXS", "D", "X", "S"): Q = [r for r in R if r["cell"] in c]; print(f"| {c} | {len(Q)} | " + " | ".join(f"{np.mean([r[k] for r in Q]):.3f}" for k in K) + " |")
