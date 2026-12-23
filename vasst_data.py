"""Data and grading of the comparison with VaSST (arXiv 2602.23561); plan: notes/vasst_plan.md.  GA = checkout of grid-audit.   python vasst_data.py test | list"""
import os, sys, numpy as np; GA = os.environ["GA"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, GA + "/audit", GA]
U5 = (1, 5)  # name: truth in raw inputs, range of each input (Feynman database: 1 to 5; simulations: 2 j to 2 j + 1)
LAWS = dict(sim1=("x1**2 - x2 + 0.5*x3**2", [(0, 1), (2, 3), (4, 5)]), sim2=("6*sin(x1)*cos(x2)", [(0, 1), (2, 3), (4, 5)]), CL=("0.07957747154594767*x1*x2/(x3*x4**2)", [U5] * 4), CPE=("x1*x2*x3*(1/x5 - 1/x4)", [U5] * 5), FCE=("x1*(x2 + x3*x4*sin(x5))", [U5] * 5), FTC=("x1*x2*(x4 - x3)/x5", [U5] * 5))
PAPER = [f"{q}/{sd}/{r}" for q in LAWS for sd in (0., .1, .2) for r in range(5)]
def paper(k):  # 2,000 rows, 90% to train on; test points: fresh ones on the same ranges (in), the next half range above (ex); against the noiseless law
    import sympy as sp; q, sd, r = k.split("/"); t, R = LAWS[q]; xs = sp.symbols(f"x1:{len(R) + 1}"); g = sp.lambdify(xs, sp.sympify(t), "numpy"); rng = np.random.default_rng([2602, 23561, list(LAWS).index(q), int(10 * float(sd)), int(r)]); lo, hi = np.array(R, float).T
    X = rng.uniform(lo, hi, (2000, len(R))); y = g(*X.T) + float(sd) * rng.standard_normal(2000); Xt, Xe = rng.uniform(lo, hi, (2000, len(R))), rng.uniform(hi, hi + (hi - lo) / 2, (2000, len(R))); return dict(X=X[:1800], y=y[:1800], Xh=X[1800:], yh=y[1800:], Xt=Xt, ft=g(*Xt.T), Xe=Xe, fe=g(*Xe.T), truth=t)
def family(s): import family as F; return F.draw(s)
def law(s): import opt_run as R, json; return R.law(s) | dict(truth=next(t["truth"] for t in json.load(open(R.LAWS + "_truths.json")) if t["seed"] == s))
def sets():
    import opt_run as R, family as F; M = {s: F.draw(s)["meta"] for s in [*range(810_000, 810_300), *range(810_500, 811_000)]}; few = [s for s in M if M[s]["p"] <= 12][:40]; wide = [s for s in M if M[s]["p"] > M[s]["N"]][:10]; assert len(few) == 40 and len(wide) == 10
    return [("paper", k) for k in PAPER] + [("few", s) for s in few] + [("wide", s) for s in wide] + [("laws", s) for s in R.block("laws")[:40]]
def draw(b, s): return paper(s) if b == "paper" else law(s) if b == "laws" else family(s)
def grade(b, s, text):  # one equation as text in x1.. -> right, errors, length; the same for every method
    import sympy as sp, new_law_run as N, family_grade as G; D = draw(b, s); xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", **({"real": True} if b in ("few", "wide") else {"positive": True})); e = N.parse(text, "", xs); assert e.free_symbols <= set(xs); n = dict(length=sum(1 for _ in sp.preorder_traversal(e)))
    if b in ("few", "wide"): return G.grade(text, D) | n
    if b == "paper": v = np.broadcast_to(np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*D["Xh"].T), float), 200); n |= dict(rmse_heldout=float(np.sqrt(np.mean((v - D["yh"]) ** 2))))  # the paper's measure
    return N.errors(e, xs, D) | N.right(e, xs, D) | n
if __name__ == "__main__":
    if sys.argv[1] == "list": print(len(sets()), sets())
    else:  # the grader on known cases: the truth, the truth with .0794 for .0796, a wrong law
        for q, (t, _) in LAWS.items(): k = f"{q}/0.1/0"; r, w = grade("paper", k, t), grade("paper", k, "x1 + x2"); assert r["right"] and r["mse_in"] < 1e-20 and not w["right"], (q, r, w); print(q, "ok, sd of the law", round(float(paper(k)["ft"].std()), 3), "noise .2 is", f"{.2 / paper(k)['ft'].std():.1%}", "of it")
        r = grade("paper", "CL/0.1/0", LAWS["CL"][0].replace("0.07957747154594767", "0.0794")); assert r["right"]; r = grade("paper", "CL/0.1/0", LAWS["CL"][0] + " + 0.001"); print("true law with an extra constant .001:", r["right"], round(r["mse_in"], 6)); print("grader ok")
