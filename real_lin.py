"""family_lin.py and family_lib.py (frozen, grid-linear bcefe73, imported unchanged from LIN) with 1/x in the term library for inputs that are positive in training (the auditor's rule for real data) and another path for lasso on large matrices with more columns than rows (big, below).  usage, rows and _own file as there; a fit can read only the _X and _y of its own fold (real_block.watch; field keys)."""
import sys, os; sys.path.insert(0, os.environ["LIN"]); import family_lin as M, family_lib as L, real_block as B
assert (M.sha(M.__file__)[:16], M.sha(L.__file__)[:16]) == ("201dda44f3832aed", "5f4b90d3dd93c4db"); lib = L.library; L.library = lambda X, y, arm: lib(X, y, arm, inv=True); L.__file__ = M.__file__ = os.path.abspath(__file__)
import json, types, sklearn.linear_model as K; CV, LA, PATHS = K.LassoCV, K.Lasso, []; big = lambda A: A.shape[1] > len(A) and A.size > 10 ** 6  # the auditor's rule, 26 December
def lcv(**k):  # every LassoCV call, the ranking of inputs for the library too.  If big: 100 penalties down to 1e-2 of the largest, as glmnet does, updates in random order; if the last one is chosen, again with the default path (1e-3).  Else unchanged
    def fit(A, y):
        if not big(A): PATHS.append("default"); return CV(**k).fit(A, y)
        f = CV(**k, eps=1e-2, selection="random").fit(A, y); last = f.mse_path_.mean(1).argmin() == len(f.alphas_) - 1; PATHS.append("1e-2, then default" if last else "1e-2"); return CV(**k, selection="random").fit(A, y) if last else f
    return types.SimpleNamespace(fit=fit)
K.LassoCV, K.Lasso = lcv, lambda **k: types.SimpleNamespace(fit=lambda A, y: LA(**k, **dict(selection="random", random_state=0) if big(A) else {}).fit(A, y))
if __name__ == "__main__":
    if sys.argv[1] == "one": B.watch(L, sys.argv[2], sys.argv[3]); p = L.print; L.print = lambda t, **k: p("ROW " + json.dumps(json.loads(t[4:]) | dict(lasso_paths=PATHS)) if t.startswith("ROW ") else t, **k); L.one(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6]), sys.argv[7])
    else: assert sys.argv[1] == "run"; M.run(*sys.argv[2:])
