"""Poisson count suite for graph_eml (noise='poisson') vs oracle GLM / parametric MLE / sklearn PoissonRegressor. usage: python bench_poisson.py [names...] > results/poisson.jsonl  (SHARD=k/n)
y ~ Poisson(f(x)), x ~ U(0, hi)^p, N train + N held-out test. Domain rule (integer y -> Poisson) = the poisson run itself (asserted: all y are integers)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, itertools, numpy as np, statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import xlogy
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GridSearchCV
import graph_eml as G, bench_unified as U
S3 = [7, 21, 38]
T = {  # name: (p, hi, mean f(X, th), true th, GLM columns, GLM link)
 "exp1": (3, 2, lambda X, t: np.exp(t[0] + t[1] * X[:, 0]), (.5, .8), lambda X: X[:, :1], "log"),
 "exp2": (3, 2, lambda X, t: np.exp(t[0] + t[1] * X[:, 0] + t[2] * X[:, 1]), (.3, .6, -.5), lambda X: X[:, :2], "log"),
 "inter": (3, 2, lambda X, t: np.exp(t[0] + t[1] * X[:, 0] * X[:, 1]), (.5, .5), lambda X: X[:, :1] * X[:, 1:2], "log"),
 "mm": (3, 4, lambda X, t: t[0] * X[:, 0] / (t[1] + X[:, 0]), (8, 1), lambda X: X[:, :1], "log"),
 "hill2": (3, 4, lambda X, t: t[0] * X[:, 0] ** 2 / (t[1] + X[:, 0] ** 2), (10, 1), lambda X: X[:, :1], "log"),
 "linoff": (3, 2, lambda X, t: t[0] + t[1] * X[:, 0], (2, 3), lambda X: X[:, :1], "identity"),
 "sp50a": (50, 1.5, lambda X, t: np.exp(t[0] + X[:, :3] @ t[1:]), (.5, .8, -.6, .5), lambda X: X[:, :3], "log"),
 "sp50b": (50, 1.5, lambda X, t: np.exp(t[0] + X[:, S3] @ t[1:]), (.3, .7, .6, -.8), lambda X: X[:, S3], "log")}
dev = lambda y, mu: float(2 * np.mean(xlogy(y, y / np.maximum(mu, 1e-6)) - (y - mu)))  # mean Poisson deviance (mu floored at 1e-6)

def sim(name, N, seed):
    p, hi, f, th, _, _ = T[name]; rng = np.random.default_rng((seed, N, len(name))); X = rng.uniform(0, hi, (2 * N, p)); mu = f(X, th); y = rng.poisson(mu).astype(float)
    return X[:N], y[:N], X[N:], y[N:], mu[N:]

def run(name, N, seed):
    p, hi, f, th, cols, link = T[name]; X, y, Xt, yt, mut = sim(name, N, seed); assert (y == np.round(y)).all() and y.min() >= 0
    out = dict(truth=name, N=N, seed=seed, p=p, dev_floor=dev(yt, mut)); t = time.time()
    r = U.fit1(X, y, "poisson", seed=seed); st = r["st"]; ok, _ = U.check(r, Xt, mut, 1e-6); mu = U.pred(st, Xt)
    out |= dict(eml_ok=ok, eml_key=U.key(st)[:200], eml_dev=dev(yt, mu), eml_minmu=float(mu.min()), eml_secs=round(r["secs"], 1), eml_mass=round(r["mass"], 3), rule_noise="poisson")
    fam = sm.families.Poisson(getattr(sm.families.links, link)()); g = sm.GLM(y, sm.add_constant(cols(X)), family=fam).fit()
    out |= dict(glm_dev=dev(yt, g.predict(sm.add_constant(cols(Xt)))))
    m = minimize(lambda t: np.sum(np.maximum(f(X, t), 1e-9) - xlogy(y, np.maximum(f(X, t), 1e-9))), th, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    out |= dict(mle_dev=dev(yt, f(Xt, m.x)))
    t = time.time(); cv = GridSearchCV(PoissonRegressor(max_iter=2000), {"alpha": np.logspace(-6, 1, 8)}, cv=5, scoring="neg_mean_poisson_deviance").fit(X, y)
    out |= dict(skl_dev=dev(yt, cv.predict(Xt)), skl_alpha=float(cv.best_params_["alpha"]), skl_secs=round(time.time() - t, 1)); return out

if __name__ == "__main__":
    for name, N, seed in U.shard(itertools.product(sys.argv[1:] or list(T), (100, 1000), range(3))): U.emit(run(name, N, seed))
