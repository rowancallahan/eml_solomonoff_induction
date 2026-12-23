"""python mild_table.py ARMS.jsonl [LINEAR.jsonl ..] : ours against every arm on the sets that have rival rows, by L / M / N; improvement of ours with its 95% credible interval (audit/posterior.py, flat prior, paired over the sets; > 0: ours better) and the verdict against the minimum amounts (.01 in error, 3 points in right answers).  GA = checkout of grid-audit; grade: its family_grade.py.
Arms ending in _own: the fitted model of a linear package itself (shrunken or averaged), graded on error only, as the family plan says; all others are equations.
Last part: squared error split into the sets where OUR equation has no input ('empty') and the others."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import numpy as np, pandas as pd, family_grade as G, posterior as Q; from multiprocessing import Pool
def iv(z, kind): q = Q.summary(z, kind); f = "{:+.3f} [{:+.3f}, {:+.3f}]" if kind == "error" else "{:+.0f} [{:+.0f}, {:+.0f}]"; c = 1 if kind == "error" else 100; return f.format(c * q["median"], c * q["lo"], c * q["hi"]) + ", " + q["verdict"]
if __name__ == "__main__":
    R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; assert len({(r["seed"], r["arm"]) for r in R}) == len(R); have = {}; [have.setdefault(r["arm"], set()).add(r["seed"]) for r in R]; keep = set.intersection(*have.values()); R = [r for r in R if r["seed"] in keep]  # the sets every arm has
    with Pool(int(os.environ.get("NP", 2))) as P: d = pd.DataFrame(P.map(G.one, R, chunksize=4))
    A = ["ours"] + [a for a in dict.fromkeys(d.arm) if a != "ours"]; X = {a: d[d.arm == a].set_index("seed").sort_index() for a in A}; o = X["ours"]; assert all(x.index.equals(o.index) for x in X.values()), {a: len(x) for a, x in X.items()}
    for n, k in [("all", o.p > 0)] + [(c, o.cell == c) for c in "LMN"] + [("N < p", o.N < o.p), ("> 8 linear", o.k > 8), ("noise 1", o.noise == 1)]:
        print(f"\n{n}: {k.sum()} sets\n| arm | squared error | improvement of ours | right terms | only ours / only it | improvement of ours, points | right variables | found | mild found | false per set | false symbolic per set | abs error | extrapolation | failed |\n|" + "---|" * 14)
        for a in A:
            x = X[a][k]; e = (o.mse_in[k] - x.mse_in).values; r = o.right[k].astype(float).values - x.right.astype(float).values; t = a == "ours"
            print(f"| {a} | {x.mse_in.mean():.4f} | " + ("" if t else iv(Q.error(-e), "error")) + (" | | | | | | | | | " if a.endswith("_own") else f" | {x.right.sum()} | " + (" | " if t else f"{(r > 0).sum()} / {(r < 0).sum()} | " + iv(Q.rate(o.right[k], x.right), "rate")) + f" | {x.variables.sum()} | {x.found.sum()} of {x.detectable.sum()} | {x.mild_found.sum()} of {x.mild.sum()} | {x.false.mean():.2f} | {x.false_sym.mean():.2f} | ") + ("" if a.endswith("_own") else f"{x.mae_in.mean():.4f}") + f" | {x.mse_ex.mean():.4f} | {x.failed.sum()} |")
    E = o.n_inputs == 0; print(f"\nsplit: ours empty in {E.sum()} sets ({', '.join(f'{c} {(E & (o.cell == c)).sum()}' for c in 'LMN')}), of these nothing detectable in {(E & (o.detectable == 0)).sum()}\n| arm | error, ours empty | error, the others | L others | M others |\n|---|---|---|---|---|")
    for a in A: x = X[a].mse_in; print(f"| {a} | {x[E].mean():.4f} | {x[~E].mean():.4f} | {x[~E & (o.cell == 'L')].mean():.4f} | {x[~E & (o.cell == 'M')].mean():.4f} |")
