"""SISSO++ (conda-forge sissopp) worker, run with the conda env python: python sisso_ref.py X.npy y.npy -> prints sympy-parsable expression.
Dimensions 1..DMAX, best by BIC. Rung 2 features (rung 1 stored, rung 2 generated on the fly), SIS 100 per step (10 for one input: only ~18 distinct features exist; bl-grid: 20 when an input is <= 0 (ODE states), where log/sqrt drop features and SIS 100 fails)."""
import sys, re, numpy as np, os, tempfile
from sissopp.sklearn import SISSORegressor
DMAX = 3
X, y = np.load(sys.argv[1]), np.load(sys.argv[2]); N = len(y)
os.chdir(tempfile.mkdtemp())
m = SISSORegressor(allowed_ops=["add", "sub", "mult", "div", "sq", "sqrt", "exp", "log", "inv"], max_rung=2, n_dim=DMAX, n_sis_select=10 if X.shape[1] == 1 else 20 if X.min() <= 0 else 100,
                   n_rung_store=1, n_rung_generate=1, verbose=False, workdir=".")
m.fit(X, y)
bic = lambda mo: N * np.log(mo.rmse ** 2) + (mo.n_dim + 1) * np.log(N)
mo = min((d[0] for d in m.solver.models), key=bic)
e = str(mo.coefs[0][-1]) + "".join(f" + ({c!r})*({f.expr})" for c, f in zip(mo.coefs[0][:-1], mo.feats))
print(re.sub(r"feature_(\d+)", lambda g: f"x{int(g.group(1)) + 1}", e).replace("^", "**"))
