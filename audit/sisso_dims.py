"""SISSO++ fit with settings of sisso_ref.py -> JSON per dimension 1..3: expr, bic; with cv: 5-fold validation MSE per fold. python(conda ref) sisso_dims.py X.npy y.npy trig|plain fit|cv"""
import sys, re, json, os, tempfile, numpy as np
from sissopp.sklearn import SISSORegressor
X, y, trig, cv = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3] == "trig", sys.argv[4] == "cv"; os.chdir(tempfile.mkdtemp())
def fit(X, y):
    m = SISSORegressor(allowed_ops=["add", "sub", "mult", "div", "sq", "sqrt", "exp", "log", "inv"] + ["sin", "cos"] * trig, max_rung=2, n_dim=3, n_sis_select=10 if X.shape[1] == 1 else 20 if X.min() <= 0 else 100, n_rung_store=1, n_rung_generate=1, verbose=False, workdir=".")
    m.fit(X, y); M = [d[0] for d in m.solver.models]; assert len(M) == 3; return M
N = len(y)
if cv:
    f = np.random.default_rng(0).permutation(N) % 5
    out = [[float(np.mean((np.asarray(mo.eval_many({f"feature_{j}": X[f == k, j].copy() for j in range(X.shape[1])})) - y[f == k]) ** 2)) for mo in fit(X[f != k], y[f != k])] for k in range(5)]
else:
    M = fit(X, y); ex = lambda mo: re.sub(r"feature_(\d+)", lambda g: f"x{int(g[1]) + 1}", str(mo.coefs[0][-1]) + "".join(f" + ({c!r})*({q.expr})" for c, q in zip(mo.coefs[0][:-1], mo.feats))).replace("^", "**")
    out = [dict(expr=ex(mo), bic=float(N * np.log(mo.rmse ** 2) + (mo.n_dim + 1) * np.log(N))) for mo in M]
print("OUT " + json.dumps(out))
