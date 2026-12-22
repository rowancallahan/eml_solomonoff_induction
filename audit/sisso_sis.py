"""SISSO++ with sin/cos: one fit at a given screen size and number of residuals.  python(conda ref) sisso_sis.py X.npy y.npy N_SIS N_RES -> secs and the three models"""
import sys, re, json, os, tempfile, time, numpy as np
from sissopp.sklearn import SISSORegressor
X, y, S, R = np.load(sys.argv[1]), np.load(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); os.chdir(tempfile.mkdtemp()); t = time.time()
m = SISSORegressor(allowed_ops=["add", "sub", "mult", "div", "sq", "sqrt", "exp", "log", "inv", "sin", "cos"], max_rung=2, n_dim=3, n_sis_select=S, n_residual=R, n_rung_store=1, n_rung_generate=1, verbose=False, workdir="."); m.fit(X, y); t = time.time() - t
ex = lambda mo: re.sub(r"feature_(\d+)", lambda g: f"x{int(g[1]) + 1}", str(mo.coefs[0][-1]) + "".join(f" + ({c!r})*({q.expr})" for c, q in zip(mo.coefs[0][:-1], mo.feats))).replace("^", "**")
print("OUT " + json.dumps(dict(secs=t, exprs=[ex(d[0]) for d in m.solver.models])))
