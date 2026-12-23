"""python linear_report.py OURS.jsonl LINEAR.jsonl LINARM.jsonl : linear_only against our default, spike-and-slab and lasso on x, 50 L sets; where the deficit of the default sits; their equation under our score.  GA as before."""
import os, sys, json; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import numpy as np, pandas as pd, family_grade as G, mild_table as T; from multiprocessing import Pool
A = ["ours", "ours_linear", "ours_linear_own", "boom5_x", "boom5_x_own", "lasso_1se_x", "lasso_min_x_own"]
def one(r): return r if "mse_in" in r else G.one(r)  # rows of prior_test.py are graded already
if __name__ == "__main__":
    R = [json.loads(l) for f in sys.argv[1:4] for l in open(f)]; L = {r["seed"] for r in R if r["arm"] == "ours_linear"}; R = [r for r in R if r["arm"] in A and r["seed"] in L]
    with Pool(4) as P: d = pd.DataFrame(P.map(one, R, chunksize=2))
    X = {a: d[d.arm == a].set_index("seed").sort_index() for a in A}; o, l = X["ours"], X["ours_linear"]; assert all(len(x) == 50 for x in X.values())
    print("| arm | error | default - it, p | linear_only - it, p | linear_only own - it, p | right | only linear_only / only it, p | found | false per set | extrapolation |\n|" + "---|" * 10)
    for a in A:
        x = X[a]; own = a.endswith("_own"); c = lambda q: "" if q is x else f"{(q.mse_in - x.mse_in).mean():+.4f}, {T.flip((q.mse_in - x.mse_in).values):.2g}"; r = l.right.astype(float).values - x.right.astype(float).values
        print(f"| {a} | {x.mse_in.mean():.4f} | {c(o)} | {c(l)} | {c(X['ours_linear_own'])} | " + ("| | | " if own else f"{x.right.sum()} | " + ("" if a == "ours_linear" else f"{(r > 0).sum()} / {(r < 0).sum()}, {T.flip(r):.2g}") + f" | {x.found.sum()} of {x.detectable.sum()} | {x.false.mean():.2f} ") + f"| {x.mse_ex.mean():.4f} |")
    print("\nwhere the deficit of the default sits (mean error; share = part of the summed difference to boom5_x)\n| part | n | " + " | ".join(A) + " | share |\n|" + "---|" * 10); D = (o.mse_in - X["boom5_x"].mse_in)
    for n, k in [("all", o.p > 0)] + [(f"noise {q}", np.isclose(o.noise, q)) for q in (.1, .3, 1.)] + [("N < p", o.N < o.p), ("N >= p", o.N >= o.p), ("1-8 terms", o.k <= 8), ("10-40 terms", o.k > 8)]: print(f"| {n} | {k.sum()} | " + " | ".join(f"{X[a].mse_in[k].mean():.3f}" for a in A) + f" | {D[k].sum() / D.sum():.0%} |")
    if not any(q["step"] for q in json.load(open(sys.argv[3] + ".steps"))): sys.exit()  # linear_arm.py ran without the rival rows
    print("\nsets with |difference| > .02, spike-and-slab's equation in our default score (nats, theirs - ours); 'prior at ln(p/5)': the prior part if a term cost ln(p / 5)")
    st = pd.DataFrame([dict(seed=q["seed"], **(q["step"] or {})) for q in json.load(open(sys.argv[3] + ".steps"))]).set_index("seed"); q = o[["p", "N", "k", "noise", "detectable"]].assign(ours=o.mse_in, linear_only=l.mse_in, boom=X["boom5_x"].mse_in, right_o=o.right, right_b=X["boom5_x"].right, diff=D).join(st); print(q[D.abs() > .02].sort_values("diff", ascending=False).round(2).to_string())
    print("summed difference %.2f; the largest 1 / 3 / 5 sets carry %s" % (D.sum(), ", ".join(f"{D.sort_values(ascending=False)[:n].sum():.2f}" for n in (1, 3, 5))), "| identical equation inputs in", int(((st.total.abs() < .01) & (st.k_ours == st.k_boom)).sum()), "sets")
