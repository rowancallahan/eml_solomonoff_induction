"""After the marks: what the difference rests on, the candidate against PySR, and the second PySR run.  Describes, decides nothing.  usage, in the grid-linear checkout: laws120_side.py BLOCK OUT [PYSR_SECOND.jsonl]"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import json, numpy as np, posterior as PO, laws120_grade as L, new_law_run as R
if __name__ == "__main__":
    block, out, *second = sys.argv[1:]; G = {}
    for q in (json.loads(l) for n in ("base", "cand") for l in open(f"{out}_{n}.jsonl")): G[q["arm"], q["seed"]] = q
    B = {D["meta"]["seed"]: D for D in R.load(block)}; K = sorted(B)
    if second: P = {r["seed"]: r for r in map(json.loads, open(second[0]))}; assert sorted(P) == K; assert all(R.reproduces(P[s], B[s]) for s in K)
    for q in L.grade([(a, P[s], B[s]) for a in ("pysr", "pysr_pick") for s in K]) if second else []: G[q["arm"] + "_2nd", q["seed"]] = q
    v = lambda a, k: np.array([G[a, s][k] for s in K], float); d = v("ours", "mse_in") - v("cand", "mse_in"); o = np.argsort(-abs(d))
    print("same equation", sum(G["ours", s]["expr"] == G["cand", s]["expr"] for s in K), "| error better / worse by > .001:", (d > .001).sum(), (d < -.001).sum()); print("largest changes", [(K[i], G["ours", K[i]]["key"][:40], round(d[i], 3)) for i in o[:8]])
    for n in (1, 2, 3): print("mean gain without the", n, "largest", round(d[o[n:]].mean(), 4))
    print("right only in the candidate", [K[i] for i in range(len(K)) if v("cand", "right")[i] > v("ours", "right")[i]], "only in ours", [K[i] for i in range(len(K)) if v("cand", "right")[i] < v("ours", "right")[i]])
    for a in ("pysr_2nd", "pysr_pick_2nd") if second else []: print(a, L.line([G[a, s] for s in K]), "| right in both runs", int((v(a, "right") * v(a[:-4], "right")).sum()))
    print(f"| the candidate against | {PO.HEAD} |\n|" + "---|" * 6)
    for a in ("pysr", "pysr_pick") + (("pysr_2nd", "pysr_pick_2nd") if second else ()): print(f"| {a}, right | {PO.show(PO.rate(v('cand', 'right').astype(bool).tolist(), v(a, 'right').astype(bool).tolist()), 'rate', .95, .03)} |\n| {a}, error | {PO.show(PO.error((v(a, 'mse_in') - v('cand', 'mse_in')).tolist()), 'error', .95, .01)} |")
