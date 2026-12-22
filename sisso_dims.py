"""SISSO++ worker (conda env python): python sisso_dims.py X.npy y.npy fit|cv [max_rung, default 2]. Adapted from audit/sisso_dims.py (origin/grid-audit).
fit: one JSON per dimension 1..3 (expr, bic). cv: 5-fold validation MSE [fold][dim]. Settings of sisso_ref.py plus sin, cos; SIS size capped at available // 3.
The lower rungs (grid.py falls back on oom / timeout) are not package defaults either."""
import sys, re, json, os, tempfile, numpy as np
from sissopp.sklearn import SISSORegressor
X, y, mode = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]; RUNG = int((sys.argv[4:] or [2])[0]); os.chdir(tempfile.mkdtemp())
ARGS = dict(allowed_ops=["add", "sub", "mult", "div", "sq", "sqrt", "exp", "log", "inv", "sin", "cos"], max_rung=RUNG, verbose=False, workdir=".")
NSIS = 10 if X.shape[1] == 1 else 20 if X.min() <= 0 else 100
def fit(X, y):
    n = NSIS
    if RUNG == 0: n = min(n, X.shape[1] // 3)  # the features are the inputs
    elif X.shape[1] <= 2:  # few inputs: every dimension takes n fresh features, so cap at (features that exist) // 3
        probe = SISSORegressor(n_dim=1, n_sis_select=1, n_rung_store=2, n_rung_generate=0, **ARGS); probe.fit(X, y); n = min(n, probe.feature_space.n_feat // 3)
    m = SISSORegressor(n_dim=3, n_sis_select=n, n_rung_store=max(RUNG - 1, 0), n_rung_generate=min(RUNG, 1), **ARGS); m.fit(X, y); M = [d[0] for d in m.solver.models]; assert len(M) == 3; return M
if mode == "cv":
    f = np.random.default_rng(0).permutation(len(y)) % 5
    out = [[float(np.mean((np.asarray(mo.eval_many({f"feature_{j}": X[f == k, j].copy() for j in range(X.shape[1])})) - y[f == k]) ** 2)) for mo in fit(X[f != k], y[f != k])] for k in range(5)]
else:
    ex = lambda mo: re.sub(r"feature_(\d+)", lambda g: f"x{int(g[1]) + 1}", str(mo.coefs[0][-1]) + "".join(f" + ({float(c)!r})*({q.expr})" for c, q in zip(mo.coefs[0][:-1], mo.feats))).replace("^", "**")
    out = [dict(expr=ex(mo), bic=float(len(y) * np.log(mo.rmse ** 2) + (mo.n_dim + 1) * np.log(len(y)))) for mo in fit(X, y)]
print("OUT " + json.dumps(out))
