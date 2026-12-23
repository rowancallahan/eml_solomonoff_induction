"""Data and grading of the comparison with VaSST (arXiv 2602.23561); plan: notes/vasst_plan.md.  GA = checkout of grid-audit.   python vasst_data.py test | list"""
import os, sys, numpy as np; GA = os.environ["GA"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, GA + "/audit", GA]
U5 = (1, 5)  # name: truth in raw inputs, range of each input (Feynman database: 1 to 5; simulations: 2 j to 2 j + 1)
LAWS = dict(sim1=("x1**2 - x2 + 0.5*x3**2", [(0, 1), (2, 3), (4, 5)]), sim2=("6*sin(x1)*cos(x2)", [(0, 1), (2, 3), (4, 5)]), CL=("0.07957747154594767*x1*x2/(x3*x4**2)", [U5] * 4), CPE=("x1*x2*x3*(1/x5 - 1/x4)", [U5] * 5), FCE=("x1*(x2 + x3*x4*sin(x5))", [U5] * 5), FTC=("x1*x2*(x4 - x3)/x5", [U5] * 5))
GROUPS = dict(CL=["x1**2/(x3*x4**2)", "x2/x1"], CPE=["x1*x2**2/x4", "x3/x2", "x5/x4"], FCE=["x1*x2", "x3*x4/x2", "x5"], FTC=["x1*sqrt(x2)*x3", "x4/x3", "x5/sqrt(x2)"])  # read from the expressions printed in the paper (appendix K), not stated there; the simulations have none
PAPER = [f"{q}/{sd}/{r}" for q in LAWS for sd in (0., .1, .2) for r in range(5)]
def paper(k):  # 2,000 rows, 90% to train on; test points: fresh ones on the same ranges (in), the next half range above (ex); against the noiseless law
    import sympy as sp; q, sd, r = k.split("/"); t, R = LAWS[q]; xs = sp.symbols(f"x1:{len(R) + 1}"); g = sp.lambdify(xs, sp.sympify(t), "numpy"); rng = np.random.default_rng([2602, 23561, list(LAWS).index(q), int(10 * float(sd)), int(r)]); lo, hi = np.array(R, float).T
    X = rng.uniform(lo, hi, (2000, len(R))); y = g(*X.T) + float(sd) * rng.standard_normal(2000); Xt, Xe = rng.uniform(lo, hi, (2000, len(R))), rng.uniform(hi, hi + (hi - lo) / 2, (2000, len(R))); return dict(X=X[:1800], y=y[:1800], Xh=X[1800:], yh=y[1800:], Xt=Xt, ft=g(*Xt.T), Xe=Xe, fe=g(*Xe.T), truth=t)
def grouped(k):  # the same rows, inputs replaced by the groups
    import sympy as sp; D = paper(k); q = k.split("/")[0]; xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}"); g = sp.lambdify(xs, [sp.sympify(t) for t in GROUPS[q]], "numpy"); return D | dict(raw=D["X"]) | {z: np.column_stack(g(*D[z].T)) for z in ("X", "Xh", "Xt", "Xe")}
def back(k, text):  # an equation in the groups -> the same in the raw inputs
    import sympy as sp, new_law_run as N; T = GROUPS[k.split("/")[0]]; z = sp.symbols(f"x1:{len(T) + 1}", positive=True); xs = sp.symbols("x1:6", positive=True); e = N.parse(text, "", z); assert e.free_symbols <= set(z); return str(sp.powsimp(sp.expand(e.subs({a: sp.sympify(t, locals={v.name: v for v in xs}) for a, t in zip(z, T)}, simultaneous=True))))
def family(s): import family as F; return F.draw(s)
def law(s): import opt_run as R, json; return R.law(s) | dict(truth=next(t["truth"] for t in json.load(open(R.LAWS + "_truths.json")) if t["seed"] == s))
def sets():
    import opt_run as R, family as F; M = {s: F.draw(s)["meta"] for s in [*range(810_000, 810_300), *range(810_500, 811_000)]}; few = [s for s in M if M[s]["p"] <= 12][:40]; wide = [s for s in M if M[s]["p"] > M[s]["N"]][:10]; assert len(few) == 40 and len(wide) == 10
    return [("paper", k) for k in PAPER] + [("grouped", k) for k in PAPER if k.split("/")[0] in GROUPS] + [("few", s) for s in few] + [("wide", s) for s in wide] + [("laws", s) for s in R.block("laws")[:40]]
def draw(b, s): return paper(s) if b == "paper" else grouped(s) if b == "grouped" else law(s) if b == "laws" else family(s)
def main_terms(b, s, text, cut=.01):  # the equation without the summands that move it by less than 1% of its own spread
    import sympy as sp, new_law_run as N; D = draw(b, s); xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", **({"real": True} if b in ("few", "wide") else {"positive": True})); T = sp.Add.make_args(sp.expand(N.parse(text, "", xs), log=False, trig=False, power_exp=False, power_base=False))
    with np.errstate(all="ignore"): v = np.array([np.broadcast_to(np.asarray(sp.lambdify(xs, t, ["numpy", "scipy"])(*D["Xt"].T), float), len(D["Xt"])) for t in T])
    k = ~(v.std(1) < cut * v.sum(0).std()); return str(sp.Add(*[t if a else float(q.mean()) for t, a, q in zip(T, k, v)]))
def grade(b, s, text):  # one equation as text in x1.. -> right, errors, length; the same for every method
    if b == "grouped": return grade("paper", s, back(s, text))
    import sympy as sp, new_law_run as N, family_grade as G; D = draw(b, s); xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", **({"real": True} if b in ("few", "wide") else {"positive": True})); e = N.parse(text, "", xs); assert e.free_symbols <= set(xs); n = dict(length=sum(1 for _ in sp.preorder_traversal(e)))
    if b in ("few", "wide"): return G.grade(text, D) | n
    if b == "paper": v = np.broadcast_to(np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*D["Xh"].T), float), 200); n |= dict(rmse_heldout=float(np.sqrt(np.mean((v - D["yh"]) ** 2))))  # the paper's measure
    return N.errors(e, xs, D) | N.right(e, xs, D) | n
if __name__ == "__main__":
    if sys.argv[1] == "dump":  # for a method in another environment; order: replicates first, so that every equation has rows early
        import json; L = []
        for i, (b, k) in enumerate(sets()): D = draw(b, k); n = f"{b}_{str(k).replace('/', '_')}"; np.savez(f"{sys.argv[2]}/{n}.npz", **{q: D[q] for q in ("X", "y", "Xt", "ft", "Xe", "fe", "Xh", "yh") if q in D}); L.append(dict(name=n, block=b, key=k, order=(int(k[-1]) if b in ("paper", "grouped") else (i % 10) / 2) + i / 1000))
        json.dump(L, open(f"{sys.argv[2]}/list.json", "w"))
    elif sys.argv[1] == "list": print(len(sets()), sets())
    else:  # the grader on known cases: the truth, the truth with .0794 for .0796, a wrong law
        for q, (t, _) in LAWS.items(): k = f"{q}/0.1/0"; r, w = grade("paper", k, t), grade("paper", k, "x1 + x2"); assert r["right"] and r["mse_in"] < 1e-20 and not w["right"], (q, r, w); print(q, "ok, sd of the law", round(float(paper(k)["ft"].std()), 3), "noise .2 is", f"{.2 / paper(k)['ft'].std():.1%}", "of it")
        for q, t in dict(CL="0.0796*x1*x2", CPE="x1*x2/x3 - x1*x2", FCE="x1 + x1*x2*sin(x3)", FTC="x1*x2/x3 - x1/x3").items(): r = grade("grouped", f"{q}/0.1/0", t); assert r["right"] and r["mse_in"] < 1e-5 and not grade("grouped", f"{q}/0.1/0", "x1 + x2")["right"], (q, r)
        r = grade("paper", "CL/0.1/0", LAWS["CL"][0].replace("0.07957747154594767", "0.0794")); assert r["right"]; r = grade("paper", "CL/0.1/0", LAWS["CL"][0] + " + 0.001"); print("true law with an extra constant .001:", r["right"], round(r["mse_in"], 6)); print("grader ok")
