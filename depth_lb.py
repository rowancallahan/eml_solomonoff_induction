"""Depth lower bounds for targets not in the depth-4 atlas: exhaustive single-tree scan (affine a + b*T) at depth 1..4,
reusing depth4_atlas.py. Best tree per depth re-scored with mpmath (50 digits); exact = rel RMS < 1e-25.
usage: python depth_lb.py  ->  results/depth_lb.jsonl"""
import json, numpy as np, mpmath as mp
from depth4_atlas import levels, pairs, scan, basis, rel_err, mp_check, EXACT

def run(TG, X, pts, var, out):
    leaves = dict(zip("1" + var, [np.ones_like(X[0])] + X)); S = levels(leaves, 4); N = len(X[0])
    y = {k: f(np, *X) for k, f in TG.items()}
    for d in range(1, 5):
        P = pairs(*S[d - 1]); Y = np.stack([y[k] - y[k].mean() for k in TG], 1)
        for (k, f), top in zip(TG.items(), scan(P, basis(N, []), Y)):
            c = sorted((max(rel_err([(None, P["A"][i] - P["L"][j])], y[k]), 1e-9), P["ra"][i] + P["rl"][j] + "E") for i, j in top)
            rel, rp = c[0]; chk = mp_check(rp, f, pts, var) or {}
            rec = dict(target=k, depth=d, rpn=rp, rel_rms_grid=rel, **chk, exact=bool(chk and chk["rel_rms_mp"] < EXACT))
            out.write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)

if __name__ == "__main__":
    out = open("results/depth_lb.jsonl", "w")
    T1 = {"-x": lambda m, x: -x, "x^2/(1+x^2)": lambda m, x: x ** 2 / (1 + x ** 2), "x/(2+x)": lambda m, x: x / (2 + x),
          "exp(x)+1": lambda m, x: m.exp(x) + 1, "x+1": lambda m, x: x + 1}
    run(T1, [np.linspace(0.2, 2, 200)], [(mp.mpf(1) / 5 + mp.mpf(9) / 5 * i / 399,) for i in range(400)], "x", out)
    run({"1/sqrt(1-x^2)": lambda m, x: 1 / m.sqrt(1 - x ** 2)}, [np.linspace(0.05, 0.95, 200)],
        [(mp.mpf(1) / 20 + mp.mpf(9) / 10 * i / 399,) for i in range(400)], "x", out)
    g = np.linspace(0.5, 3, 12)
    run({"x^y": lambda m, x, y: x ** y}, [a.ravel() for a in np.meshgrid(g, g)],
        [(mp.mpf(1) / 2 + mp.mpf(5) / 2 * i / 29, mp.mpf(1) / 2 + mp.mpf(5) / 2 * j / 29) for i in range(30) for j in range(30)], "xy", out)
