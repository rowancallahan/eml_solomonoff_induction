"""MCMC (mcmc_eml) vs exhaustive enumeration and SVI proposals (wide_eml) at noise levels 1%, 5%, 20% of sd(f).
usage: python mcmc_bench.py noise {enum|svi} [targets]     -> results/mcmc_noise_{enum,svi}.jsonl  (18 wide targets + T4a)
       python mcmc_bench.py mcmc {prior|dd|svi_prop|svi_init} [seeds] -> results/mcmc_runs.jsonl (7 targets)
       python mcmc_bench.py scaling                -> results/mcmc_scaling.jsonl
       python mcmc_bench.py priorcheck             -> asserts the beta = 0 chain samples the prior
Recovery = bench_wide.close: top function, free constants refit to the noiseless target on 2000 fresh points."""
import sys, json, time, warnings, multiprocessing as mp, numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, autoguide
import bench, bench_wide as B, wide_eml as W, mcmc_eml as M
warnings.filterwarnings("ignore")
B.T["T4a depth-4 tree"] = (lambda X: bench.TARGETS["T4a (7 nodes)"][0](X[:, 0]), [(.2, 2)], False)  # not in the D=3 library
TARGETS = ["x^2", "x*y", "gravity G m1 m2/r^2", "KE m v^2/2", "Arrhenius 3 exp(-2/T)", "KE+PE m v^2/2 + m g h", "T4a depth-4 tree"]
LEVELS, CHAINS, SECS = (.01, .05, .2), 8, 5.0

def data(name, level, seed, n=300):
    f, box, _ = B.T[name]; rng = np.random.default_rng(seed); lo, hi = np.array(box).T
    X = rng.uniform(lo, hi, (n, len(box))); fx = f(X); y = fx + level * fx.std() * rng.standard_normal(n)
    Xg = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box)))
    return X, y, Xg, f(Xg)
B.data = data  # bench_wide.run_wide(name, level, seed, method) now uses these noise levels

def lib_for(X):
    return W.library(X, 3 if X.shape[1] == 1 else 2, mono=min(3, X.shape[1]))

def svi_q(Phi, y, link, lp, steps=2000, restarts=4, u0=-2.0, seed=0, pilot=None):
    """q(z_k = 1) of wide_eml.svi_sets' relaxed-Bernoulli SVI, averaged over restarts, at the end of annealing."""
    A, r0 = map(jnp.asarray, W.standardize(Phi, y, link, pilot)); K = A.shape[1]; r0 = r0 / jnp.std(r0)
    def model(temp):
        z = jax.nn.sigmoid(numpyro.sample("u", dist.Logistic(jnp.asarray(lp), 1.0)) / temp)
        b = numpyro.sample("b", dist.Normal(0, 1).expand([K]))
        numpyro.sample("y", dist.Normal(A @ (z * b) * jnp.sqrt(len(r0)), numpyro.sample("s", dist.HalfNormal(1.0))), obs=r0)
    init = numpyro.infer.init_to_value(values={"u": jnp.full(K, u0), "b": jnp.zeros(K)})
    svi = SVI(model, autoguide.AutoNormal(model, init_loc_fn=init, init_scale=0.5), numpyro.optim.Adam(0.02), Trace_ELBO())
    temps = jnp.asarray(0.05 ** np.linspace(0, 1, steps))
    def run(key):
        st = jax.lax.scan(lambda s_, T: (svi.update(s_, T)[0], None), svi.init(key, 1.0), temps)[0]; p = svi.get_params(st)
        return jax.scipy.stats.norm.cdf(p["u_auto_loc"] / p["u_auto_scale"])
    return np.asarray(jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(seed), restarts))).mean(0)

PROB, INIT = None, (frozenset(), "id")
def _chain(seed): return M.run_chain(PROB, SECS, seed, init=INIT)

def run_chains(pr, n, seed, init=(frozenset(), "id")):
    global PROB, INIT
    PROB, INIT = pr, init
    with mp.get_context("fork").Pool(4) as pool: return pool.map(_chain, [1000 * seed + i for i in range(n)])

def is_true(rep, Xg, fg):
    S, link = rep[:2]
    if not S: return False
    S = list(S); mu, term = W.refit(dict(S=range(len(S)), fixed={}, link=link), dict(trees=S), Xg, fg)
    return B.close(mu, fg, term)

def summarize(chains, Xg, fg, t):
    post = M.posterior(chains, t); rep = {k: v for ch in chains for k, v in ch["rep"].items() if v[3] <= t}
    best = max(rep, key=lambda k: rep[k][2])  # best exactly-scored function visited so far (MCMC as search)
    cand = list(post)[:20] + sorted(rep, key=lambda k: -rep[k][2])[:5]
    tr = {k: is_true(rep[k], Xg, fg) for k in dict.fromkeys(cand)}
    half = [M.posterior(chains[:len(chains) // 2], t), M.posterior(chains[len(chains) // 2:], t)]
    top = next(iter(post)); st = next(iter(M.posterior(chains, t, level=2).items()))
    return dict(t=t, rec_top=tr[top], rec_top_state=is_true(st[0], Xg, fg), top_state_mass=round(st[1], 4), true_mass=round(sum(m for k, m in post.items() if tr.get(k)), 4),
                rec_best_visited=tr[best], top_mass=round(post[top], 4),
                groupA_top_mass=round(half[0].get(top, 0), 4), groupB_top_mass=round(half[1].get(top, 0), 4),
                groups_agree=next(iter(half[0])) == next(iter(half[1])), n_functions=len(post))

def run_mcmc(name, level, seed, variant):
    X, y, Xg, fg = data(name, level, seed); t0 = time.time(); pool, init = None, (frozenset(), "id")
    if variant != "prior":
        lib = lib_for(X); pool = dict(trees=lib["trees"], Phi=lib["Phi"])
        if variant.startswith("svi"):
            lp = W.log_prior(lib["bits"]); q = {l: svi_q(lib["Phi"], y, l, lp) for l in ("id", "log")}
            if variant == "svi_prop":
                pool["wl"] = {l: q[l] / q[l].sum() for l in q}
            else:  # init: the columns with q > .5 (at most 4) under the link with the larger total q
                l = max(q, key=lambda l: q[l].max()); init = (frozenset(lib["trees"][k] for k in np.argsort(-q[l])[:4] if q[l][k] > .5), l)
                pool = None
    pre = time.time() - t0; pr = M.Problem(X, y, pool)
    t1 = time.time(); chains = run_chains(pr, CHAINS, seed, init); wall = time.time() - t1
    out = dict(target=name, level=level, seed=seed, variant=variant, pre_secs=round(pre, 1), wall=round(wall, 1),
               cpu=round(pre + CHAINS * SECS, 1), sweeps=int(np.mean([c["sweeps"] for c in chains])))
    out["curve"] = [summarize(chains, Xg, fg, t) for t in (.5, 1, 2, 3, 4, SECS)]
    return out

def run_scaling():
    global CHAINS
    X, y, Xg, fg = data("gravity G m1 m2/r^2", .05, 0); lib = lib_for(X)
    for n in (1, 2, 4, 8, 16):
        pr = M.Problem(X, y, dict(trees=lib["trees"], Phi=lib["Phi"])); t = time.time(); ch = run_chains(pr, n, 0)
        s = summarize(ch, Xg, fg, SECS) if n > 1 else {}
        print(json.dumps(dict(chains=n, wall=round(time.time() - t, 1), total_sweeps=sum(c["sweeps"] for c in ch),
                              cold_samples=sum(len(c["trace"]) for c in ch), **s)), flush=True)

def prior_check(secs=60):
    """beta = 0: the sampler must reproduce the prior restricted to valid states (checks the RJ / grow-prune ratios)."""
    rng = np.random.default_rng(0); X = rng.uniform(.5, 3, (40, 2)); y = X[:, 0] * X[:, 1] + .1 * rng.standard_normal(40)
    pr = M.Problem(X, y); size = lambda S: sum(sum(1 for _ in M.nodes(t)) for t in S)
    ch = M.run_chain(pr, secs, 1, betas=(0.0,), thin=1); st = [e[2][0] for e in ch["trace"]][len(ch["trace"]) // 5:]
    ref = []
    while len(ref) < 20000:
        k = rng.poisson(M.RHO); S = frozenset(M.draw_tree(rng, 2) for _ in range(k))
        if len(S) == k and np.isfinite(pr.lml(S, "id")[0]) and np.isfinite(pr.lml(S, "log")[0]): ref.append(S)
    pk = lambda Ss: [round(np.mean([len(S) == k for S in Ss]), 3) for k in range(4)]
    out = dict(steps=len(st), mcmc_PK=pk(st), ref_PK=pk(ref), mcmc_size=round(np.mean([size(S) for S in st]), 2),
               ref_size=round(np.mean([size(S) for S in ref]), 2))
    assert max(abs(a - b) for a, b in zip(out["mcmc_PK"], out["ref_PK"])) < .03 and abs(out["mcmc_size"] - out["ref_size"]) < .15, out
    print(json.dumps(out))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "noise":
        for name in sys.argv[3:] or list(B.T):
            for level in LEVELS:
                for seed in range(3):
                    print(json.dumps(B.run_wide(name, level, seed, sys.argv[2])), flush=True)
    elif mode == "mcmc":
        seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        for name in TARGETS:
            for level in LEVELS:
                for seed in range(seeds):
                    print(json.dumps(run_mcmc(name, level, seed, sys.argv[2])), flush=True)
    elif mode == "priorcheck":
        prior_check()
    elif mode == "scaling":
        run_scaling()
