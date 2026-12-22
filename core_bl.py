"""BMS / LassoCV / susieR on the core_poly sets. Copy into a checkout of branch core-poly (grid-linear's bl_ref.py is already there) and run:
HOST_FACTOR=f BMS_DIR=.. python core_bl.py run {bms,lasso2,susier2} 720108 108 OUT.jsonl
bms, lasso2: core_poly's own. susier2: susieR on inputs, squares and pairwise products, L = max(10, columns/10), PIP > .5, intercept by mean residual (as bl_grid).
BMS's fac(z) = z! is read as gamma(z + 1) (rand_base has gamma(z))."""
import sys, time, types, subprocess, numpy as np, sympy
import core_poly as P, rand_base as R
def susier2(D, B):
    import bl_ref; from sklearn.preprocessing import PolynomialFeatures
    t = time.time(); F = PolynomialFeatures(2, include_bias=False).fit(D["X"]); A = F.transform(D["X"]); S, b = bl_ref.fit("susier_Lp", A, D["y"]); c = np.zeros(A.shape[1]); c[S] = b; a = float(np.mean(D["y"] - A @ c)); secs = time.time() - t
    return lambda X: a + F.transform(X) @ c, {frozenset((j, int(k)) for j, k in enumerate(F.powers_[i]) if k): float(c[i]) for i in S}, dict(secs=secs, intercept=a)
P.susier2 = susier2
R.sp = types.SimpleNamespace(**vars(sympy) | dict(gamma=lambda a: sympy.gamma(a + 1)))  # only BMS's `fac` uses it
P.subprocess = types.SimpleNamespace(run=lambda a, **k: subprocess.run(["core_bl.py" if x == "core_poly.py" else x for x in a], **k))  # job() calls core_poly.py by name
if __name__ == "__main__":
    if sys.argv[1] == "one": P.one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    else: P.run(*sys.argv[2:])
