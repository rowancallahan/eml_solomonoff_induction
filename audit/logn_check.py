"""Recount of the lognormal harm check (real-data ab3babb3) from its raw rows, with own code for errors and the exp(v / 2) correction.  usage: FAMILY=family_logn FAMILY_DIR=audit logn_check.py RAW.jsonl GRADED.json   (family_logn.py and the grid-linear checkout on the path)"""
import os, sys, json, numpy as np, sympy as sp, multiprocessing, family_logn as F, family_grade as G, new_law_run as R, posterior as PO
def one(r):
    D = F.draw(r["seed"]); M = D["meta"]; X, xs = D["X"], G.syms(M["p"]); o = dict(seed=r["seed"], half=M["half"], s=M["s"], any=any(t["seen"] for t in M["terms"])); t = D["ft"] * M["mean"]
    for a in ("now", "normal"):
        e = R.parse(r[a]["expr"], "", xs); f = sp.lambdify([xs], e, ["numpy", "scipy"]); g = lambda Z: np.broadcast_to(np.asarray(f(list(Z.T)), float), len(Z)); c = 1.
        if r[a]["noise"] == "lognormal": w = np.log(D["y"] / g(X)); c = np.exp((w ** 2).sum() / (len(w) - 1 - r[a]["K"]) / 2)
        v = c * g(D["Xt"]); o[a + "_right"] = bool(G.grade(r[a]["expr"], D)["right"]); o[a + "_sq"] = min(1., float(((v - t) ** 2).mean() / t.var())) if np.isfinite(v).all() else 1.
    return o
if __name__ == "__main__":
    W = [json.loads(l) for l in open(sys.argv[1])]; A = [r for r in W if r["seed"] in F.BLOCK]; assert len(A) == 200 == len({r["seed"] for r in A}) and all(r["status"] == "ok" for r in A)
    with multiprocessing.Pool(3) as P: Q = P.map(one, A, chunksize=4)
    T = {q["seed"]: q for q in json.load(open(sys.argv[2]))}; print("agree with their graded rows: right", all(q[a + "_right"] == T[q["seed"]][a + "_right"] for q in Q for a in ("now", "normal")), "| largest difference in error", max(abs(q[a + "_sq"] - T[q["seed"]][a + "_smeared_sq_in"]) for q in Q for a in ("now", "normal")))
    order = {r["seed"]: i for i, r in enumerate(A)}; print(f"| sets | n | right now | normal only | harm, points, 80% | error now | normal only | harm, 80% |\n|" + "---|" * 8); f = lambda z, m, d: "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(*(m * np.percentile(z, [50, 10, 90])), d=d)
    for n, k in [("all", lambda q: True), ("A, the family's laws", lambda q: q["half"] == "A"), ("B, multiplicative laws", lambda q: q["half"] == "B")] + [(f"{h}, s = {s}", lambda q, h=h, s=s: q["half"] == h and q["s"] == s) for h in "AB" for s in F.NS] + [("with a detectable term", lambda q: q["any"]), ("first half of the run", lambda q: order[q["seed"]] < 100), ("second half of the run", lambda q: order[q["seed"]] >= 100)]:
        Z = [q for q in Q if k(q)]; v = lambda c: np.array([float(q[c]) for q in Z]); print(f"| {n} | {len(Z)} | {v('now_right').mean():.3f} | {v('normal_right').mean():.3f} | {f(PO.rate(v('now_right') > 0, v('normal_right') > 0), 100, 1)} | {v('now_sq').mean():.3f} | {v('normal_sq').mean():.3f} | {f(PO.error(v('normal_sq') - v('now_sq')), 1, 3)} |")
    N = [q for q in T.values() if q["side"] == "normal"]; print("side 2, normal is true:", len(N), "sets, lognormal chosen", sum(q["chosen"] == "lognormal" for q in N), "| right now", sum(q["now_right"] for q in N), "normal only", sum(q["normal_right"] for q in N))
