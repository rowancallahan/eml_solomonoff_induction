"""NumPyro baselines for graph-v2 inference (notes/infer_rb.md).
usage: python numpyro_cmp.py consts > results/np_consts.jsonl   fixed true structure: free constants by NUTS vs graph_eml's LM + Laplace (interval width, 90% coverage, time)
       python numpyro_cmp.py incl > results/np_incl.jsonl       root inclusion over a small constant-free pool: DiscreteHMCGibbs vs graph_eml.run (time to the MAP)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, functools, numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, DiscreteHMCGibbs, init_to_value
import graph_eml as G, bench_classic as BC, bench_unified as U
jax.config.update("jax_enable_x64", True)
x1 = ("x", 0)
STRUCT = {"Arrhenius 5 exp(-4/T)": [("exp", ("sc", ("inv", x1)))], "Michaelis-Menten 2 S/(0.5 + S)": [("div", x1, ("sh", x1))],
          "Gompertz 5 exp(-3 exp(-0.5 t))": [("exp", ("sc", ("exp", ("sc", x1))))], "logistic 10/(1 + 9 exp(-0.8 t))": [("inv", ("sh", ("exp", ("sc", x1))))],
          "damped exp(-0.3 t) cos(2 t)": [("mul", ("cos", ("sc", x1)), ("exp", ("sc", x1)))], "Bateman 5(exp(-0.2 t) - exp(-1.5 t))": [("exp", ("sc", x1)), ("exp", ("sc", x1))]}
JU = dict(sq=jnp.square, cube=lambda a: a ** 3, sqrt=jnp.sqrt, inv=lambda a: 1 / a, neg=jnp.negative, exp=jnp.exp, ln=jnp.log, sin=jnp.sin, cos=jnp.cos)
JB = dict(add=jnp.add, sub=jnp.subtract, mul=jnp.multiply, div=jnp.divide, eml=lambda a, b: jnp.exp(a) - jnp.log(b))
def jev(e, X, th):  # graph_eml.ev in JAX (th: iterator over the free constants, same order)
    o = e[0]
    if o in ("x", "1"): return X[:, e[1]] if o == "x" else jnp.ones(len(X))
    if o in ("sc", "sh"): c = float(e[2]) if len(e) > 2 else next(th); v = jev(e[1], X, th); return c * v if o == "sc" else c + v
    return JU[o](jev(e[1], X, th)) if o in JU else JB[o](jev(e[1], X, th), jev(e[2], X, th))

def model(X, y, trees, n, s):  # y ~ N(a + sum_k b_k root_k(x; th), sigma): wide priors (data scale), the structure fixed
    th = numpyro.sample("th", dist.Normal(0., 10.).expand([n])); a = numpyro.sample("a", dist.Normal(0., 100 * s))
    with numpyro.plate("roots", len(trees)): b = numpyro.sample("b", dist.Normal(0., 100 * s))
    it = iter([th[i] for i in range(n)]); F = jnp.stack([jev(e, X, it) for e in trees]); sig = numpyro.sample("sigma", dist.HalfNormal(s))
    numpyro.sample("y", dist.Normal(a + b @ F, sig), obs=y)

def consts():
    for name, lvl, seed in [(n, l, s) for n in STRUCT for l in (.01, .05) for s in range(5)]:
        X, y, Xg, fg = BC.data(name, lvl, seed); trees = tuple(sorted(map(G.canon, STRUCT[name]), key=repr)); m = G.Model(X, y)
        g = G.Model(Xg, fg).state(0, [(e, None) for e in trees]).items(); t0 = time.time(); st = m.state(0, g); t1 = time.time()  # LM started in the true basin (refit to the noiseless f); assert np.isfinite(st.lp), name
        ok, info = U.check(dict(st=st, m=m), Xg, fg, 1e-6); assert ok, name; K, n = len(trees), len(st.v) - 1 - len(trees); v, se = np.array(info["v"]), np.array(info["se"])
        mc = MCMC(NUTS(functools.partial(model, trees=trees, n=n, s=float(np.std(y))), init_strategy=init_to_value(values=dict(th=jnp.array(st.v[1 + K:]), a=st.v[0], b=jnp.array(st.v[1:1 + K]), sigma=float(np.std(y)) / 10))), num_warmup=1000, num_samples=2000, progress_bar=False)
        mc.run(jax.random.PRNGKey(seed), jnp.array(X), jnp.array(y)); t2 = time.time(); z = mc.get_samples(); th = np.array(z["th"]); q = np.quantile(th, [.05, .95], 0)
        U.emit(dict(target=name, lvl=lvl, seed=seed, true=v[1 + K:].tolist(), laplace=st.v[1 + K:].tolist(), laplace_se=se[1 + K:].tolist(), nuts_mean=th.mean(0).tolist(), nuts_sd=th.std(0).tolist(),
                    laplace_cov90=(np.abs(st.v[1 + K:] - v[1 + K:]) <= 1.645 * se[1 + K:]).tolist(), nuts_cov90=((q[0] <= v[1 + K:]) & (v[1 + K:] <= q[1])).tolist(),
                    sd_ratio=(th.std(0) / se[1 + K:]).tolist(), sec_laplace=t1 - t0, sec_nuts=t2 - t1, nuts_rhat_max=float(max(numpyro.diagnostics.summary(th[None])["Param:0"]["r_hat"].max(), 0))))

def sim(seed, p=50, N=60, k=8, rho=.7):  # sparse linear, AR(1)-correlated inputs on (.5, 3): y = 1 + sum of k terms c_j x_j + noise (SNR 5)
    from scipy.stats import norm; r = np.random.default_rng([seed, 7]); Z = r.standard_normal((N, p))
    for j in range(1, p): Z[:, j] = rho * Z[:, j - 1] + np.sqrt(1 - rho ** 2) * Z[:, j]
    X = .5 + 2.5 * norm.cdf(Z); f = 1 + X[:, r.choice(p, k, replace=False)] @ (r.choice([-1, 1], k) * r.uniform(.5, 3, k)); return X, f + np.std(f) / 5 * r.standard_normal(N)

def incl_model(Fc, zc, bits, N, c0):  # gamma_j ~ inclusion of leaf root x_j; graph_eml prior + closed-form g-prior evidence (normal, top 0, constant-free roots)
    P = Fc.shape[1]
    with numpyro.plate("pool", P): g = numpyro.sample("g", dist.Bernoulli(.5))
    K = g.sum(); A = Fc.T @ Fc * jnp.outer(g, g) + jnp.diag(1. - g); v = (Fc.T @ zc) * g; rss = zc @ zc - v @ jnp.linalg.solve(A, v)
    lp = jax.scipy.special.gammaln(K + 1.) - jnp.log(2.) * (K + 1 + np.log2(1.25) + bits * K) + c0 + (N - 1 - K) / 2 * jnp.log1p(N) - (N - 1) / 2 * jnp.log1p(N * rss / (zc @ zc))
    numpyro.factor("lp", lp - P * jnp.log(.5)); numpyro.sample("u", dist.Normal(0., 1.))

def incl():
    for seed in range(10):
        X, y = sim(seed); N, P = X.shape; tb = time.time(); G.run(X, y, "normal", chains=4, betas=(1.,), sweeps=1, seed=seed, level=-1, mv=dict(informed=.6, block=.4)); tb = time.time() - tb; t0 = time.time(); m, tr = G.run(X, y, "normal", chains=4, betas=(1.,), sweeps=60, seed=seed, level=-1, mv=dict(informed=.6, block=.4)); t1 = time.time()
        best = max((s for t in tr for s in t), key=lambda s: s.lp); first = min(next(i for i, s in enumerate(t) if s is best) if best in t else len(t) for t in tr)
        zc = m.z - m.z.mean(); Fc = X - X.mean(0); bits = G.bits([("x", 0)], P); assert abs(m.lprior(0, (("x", 0),)) - (-np.log(2) * (2 + np.log2(1.25) + bits))) < 1e-9
        mod = functools.partial(incl_model, jnp.array(Fc), jnp.array(zc), bits, N, m.c0); mc = MCMC(DiscreteHMCGibbs(NUTS(mod)), num_warmup=0, num_samples=20000, progress_bar=False)
        t2 = time.time(); mc.run(jax.random.PRNGKey(seed)); g = np.array(mc.get_samples()["g"]); t3 = time.time(); on = np.array([("x", j) in best.trees for j in range(P)]); hit = np.flatnonzero((g == on).all(1))
        U.emit(dict(seed=seed, map=U.key(best), map_lp=best.lp, custom_secs=t1 - t0, custom_sweeps_to_map=int(first), custom_secs_to_map=tb + (t1 - t0 - tb) * first / len(tr[0]), custom_build_secs=tb,
                    numpyro_secs=t3 - t2, numpyro_iters_to_map=int(hit[0]) if len(hit) else None, numpyro_secs_to_map=(t3 - t2) * (hit[0] + 1) / len(g) if len(hit) else None, numpyro_map_freq=len(hit) / len(g)))

if __name__ == "__main__": dict(consts=consts, incl=incl)[sys.argv[1]]()
