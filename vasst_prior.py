"""Does the prior itself prefer the wrong equation?  No search: log posterior of the true law (best of a few writings) against the printed equation of main-next, at w = 1/2 and at the old share.   GA, NEW = checkouts.   python vasst_prior.py OLD_GRADED NEW_GRADED
A printed equation does not say which tree it came from, so for it an upper bound is used: evidence at its own training error, prior probability 1, and first no constant charged for (<=), then each distinct decimal it prints, less the intercept, charged as a free constant (or as a cheapest rational, if that costs less) (~). True law above the bound: the prior cannot be the reason. CL's are written as trees by hand and scored exactly."""
import os, sys, json, re, numpy as np, vasst_data as V; sys.path.insert(0, os.environ["NEW"]); import model as M, sympy as sp
x = lambda j: ("x", j); m = lambda *a: a[0] if len(a) == 1 else ("mul", a[0], m(*a[1:])); f = ("sin", x(4))
TRUE = dict(CL=[[("div", ("div", ("mul", x(0), x(1)), x(2)), ("sq", x(3)))]], FCE=[[m(x(0), x(1)), m(x(0), x(2), x(3), f)], [("mul", x(0), ("add", x(1), m(x(2), x(3), f)))]],
            CPE=[[m(x(0), x(1), x(2), ("sub", ("inv", x(4)), ("inv", x(3))))], [("div", m(x(0), x(1), x(2)), x(4)), ("div", m(x(0), x(1), x(2)), x(3))]])
WRONG = {"CL/0.2/1": [("mul", x(0), x(1)), x(2), x(3)], "CL/0.2/3": [x(j) for j in range(4)], "CL/0.2/4": [x(j) for j in range(4)]}
J = lambda p: {(r["block"], r["key"]): r for r in map(json.loads, open(p))}; A, B = J(sys.argv[1]), J(sys.argv[2]); print("set | true law at 1/2, at W0 | printed at 1/2, at W0 (<= upper bound) | verdict")
for k in sorted(k for k in A if k[0] == "paper" and A[k]["right"] and not B[k]["right"]):
    D = V.draw(*k); X, y = D["X"], D["y"]; mo = [M.Model(X, y, "normal", w) for w in (M.SHARE, M.W0)]; t = [max(float(q.score(0, tuple(map(M.canon, T))).lp) for T in TRUE[k[1].split("/")[0]]) for q in mo]
    if k[1] in WRONG: p = [float(q.score(1, tuple(WRONG[k[1]])).lp) for q in mo]; s = ""
    else: xs = sp.symbols(f"x1:{X.shape[1] + 1}"); e = sp.lambdify(xs, sp.sympify(B[k]["expr"]), "numpy")(*X.T); p = [float(q.lev(np.sum((y - e) ** 2), 0)) for q in mo]; s = "<= "; n = len({c.lstrip("0.") for c in re.findall(r"\d+\.\d+(?:e[-+]?\d+)?", B[k]["expr"])}) - 1; c = min(np.log1p(len(y)) / 2, M.LN2 * (M.LZ + M.CR)); q2 = p[0] - n * c; s = f"~ {q2:.1f} with {n} constants, <= "
    print(k[1], "|", *(f"{v:.1f}" for v in t), "|", s, *(f"{v:.1f}" for v in p), "|", *("true law higher" if a > b else "WRONG ONE HIGHER" if not s else "open" for a, b in zip(t, p)))
