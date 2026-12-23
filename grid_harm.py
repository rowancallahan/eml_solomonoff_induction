"""python grid_harm.py GRID_ROWS.jsonl : harm check of the frequency grid on 810,000-810,199, p > 12, against the stored answers of a331ec8 (results/mild_decide*.jsonl, another host: no times).  GA as in grid_test.py"""
import os, sys, json; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import numpy as np, pandas as pd, family as F, family_grade as G, posterior as Q; from multiprocessing import Pool
def g(r): D = F.draw(r["seed"]); return dict(seed=r["seed"], lp=r["lp"]) | G.grade(r["map_eq"], D)
if __name__ == "__main__":
    n = pd.read_json(sys.argv[1], lines=True).set_index("seed").sort_index(); R = [r for f in ("results/mild_decide.jsonl", "results/mild_decide_2.jsonl") for r in map(json.loads, open(f)) if r["seed"] in n.index]
    with Pool(4) as P: o = pd.DataFrame(P.map(g, R)).set_index("seed").sort_index()
    assert o.index.equals(n.index)
    for c, k in [("all", n.p > 0)] + [(c, n.cell == c) for c in "LM"]:
        u, v = o[k], n[k]; print(f"{c}: {k.sum()} sets | error {u.mse_in.mean():.4f} -> {v.mse_in.mean():.4f}, {Q.show(Q.error(u.mse_in - v.mse_in, .02), 'error', .8)} | right {u.right.sum()} -> {v.right.sum()}, {Q.show(Q.rate(v.right, u.right, .05), 'rate', .8)} | mild {u.mild_found.sum()} -> {v.mild_found.sum()} of {u.mild.sum()} | false symbolic {u.false_sym.sum()} -> {v.false_sym.sum()} | false {u.false.sum()} -> {v.false.sum()}")
    c = ["mse_in", "right", "mild_found", "false_sym", "lp"]; k = (o.lp - n.lp).abs() > .01; print(k.sum(), "sets with another answer; score higher in", (n.lp > o.lp + .01).sum(), "lower in", (n.lp < o.lp - .01).sum()); print(n[k][["cell", "p", "N", "mild", "secs"]].join(o[k][c]).join(n[k][c], rsuffix="_grid").round(3).to_string())
