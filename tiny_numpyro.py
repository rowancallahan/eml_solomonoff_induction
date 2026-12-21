"""graph-v2's posterior on tiny graphs as a NumPyro model:  p(top, S | y) ∝ 2^-bits(top, S) p(y | top, S, noise).
Sites: top (uniform over the model's tops), a plate of KMAX = 2 root slots r_k in {0 = empty, 1..M = catalog tree}; the root multiset is {r_k != 0}.
  log prior    = log K! - sum log(count!) - ln2 (K + 1 + 2 top + sum_k bits(r_k))  (graph_eml.lprior; bits add up: no subgraph is shared at <= 2 op nodes)
  log evidence = closed form here (JAX) when it is exact in graph_eml: constant-free roots with normal + top 0 or lognormal + top 1
                 (Zellner g = N on b, flat a, 1/sigma);  otherwise graph_eml's Laplace value (LM fit of the free constants is not re-implemented: table).
  Which structures are states at all (finite score: affine-class representative, full rank, <= 2 op nodes in total) comes from graph_eml.
Two ordered slot assignments give the same multiset {a, b}, a != b: the factor subtracts log 2 there, so the marginal over multisets is the posterior."""
import numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from jax.scipy.special import gammaln
from numpyro.infer import MCMC, NUTS, DiscreteHMCGibbs, init_to_value
import graph_eml as G
jax.config.update("jax_enable_x64", True)

def arrays(m, TR, lev):
    """m: graph_eml model, TR: catalog trees, lev[t][(a, b)] = graph_eml log evidence of state (top t, slots a, b) (missing: not a state)."""
    M = len(TR) + 1; F = np.zeros((m.N, M)); free = np.array([0] + [G.nth(e) for e in TR])
    for j, e in enumerate(TR, 1):
        if not free[j]: F[:, j] = G.ev(e, m.X, None)
    ok = np.isfinite(F).all(0); F[:, ~ok] = 0; zc = m.z - m.z.mean(); Fc = F - F.mean(0)
    tab = np.full((2, M, M), -np.inf)
    for t in lev:
        for (a, b), v in lev[t].items(): tab[t, a, b] = tab[t, b, a] = v
    return dict(tops=jnp.array([0. if t in m.tops else -np.inf for t in (0, 1)]), bits=jnp.array([0] + [G.bits([e], m.p) for e in TR]), cf=jnp.array((free == 0) & ok),
                Gr=jnp.array(Fc.T @ Fc), xy=jnp.array(Fc.T @ zc), zz=zc @ zc, N=m.N, ly=float(np.log(m.y).sum()) if m.noise == "lognormal" else 0.,
                ctop={"normal": 0, "lognormal": 1}.get(m.noise, -1), tab=jnp.array(tab))

def lprior(A, t, a, b):
    K = (a > 0) * 1 + (b > 0) * 1; return gammaln(K + 1.) - gammaln(1. + 2 * ((a == b) & (a > 0))) * 1 - jnp.log(2.) * (K + 1 + 2 * t + A["bits"][a] + A["bits"][b])

def lev_closed(A, a, b):  # g-prior evidence of z ~ N(a0 + b_a F_a + b_b F_b, sigma), empty slot = column 0 = zeros
    N, ia, ib = A["N"], (a > 0) * 1, (b > 0) * 1; Gr, x = A["Gr"], A["xy"]
    S = jnp.array([[Gr[a, a] + (1 - ia), Gr[a, b] * ia * ib], [Gr[a, b] * ia * ib, Gr[b, b] + (1 - ib)]]); v = jnp.array([x[a] * ia, x[b] * ib])
    rss = A["zz"] - v @ jnp.linalg.solve(S, v); d = ia + ib
    c0 = gammaln((N - 1) / 2) - (N - 1) / 2 * jnp.log(jnp.pi * A["zz"]) - jnp.log(N) / 2 - A["ly"]
    return c0 + (N - 1 - d) / 2 * jnp.log1p(N) - (N - 1) / 2 * jnp.log1p(N * rss / A["zz"])

def closed(A, t, a, b): return (t == A["ctop"]) & A["cf"][a] & A["cf"][b]
def logpost(A, t, a, b):  # log joint of one ordered slot assignment
    tab = A["tab"][t, a, b]; lev = jnp.where(jnp.isfinite(tab), jnp.where(closed(A, t, a, b), lev_closed(A, a, b), tab), -jnp.inf)
    return A["tops"][t] + lprior(A, t, a, b) + lev - jnp.log(2.) * (a != b)

def model(A):
    t = numpyro.sample("top", dist.Categorical(logits=jnp.zeros(2)))
    with numpyro.plate("slots", 2):
        r = numpyro.sample("r", dist.Categorical(logits=jnp.zeros(A["Gr"].shape[0])))
    numpyro.factor("score", jnp.maximum(logpost(A, t, r[0], r[1]), -1e4))  # floor: DiscreteHMCGibbs starts at a prior draw; mass e^-1e4 ~ 0
    numpyro.sample("u", dist.Normal(0., 1.))  # DiscreteHMCGibbs needs one continuous site; independent of the structure

def enumerate_all(A):  # exact log joint on the whole (top, r0, r1) grid
    M = A["Gr"].shape[0]; f = jax.jit(jax.vmap(lambda a, b, t: logpost(A, t, a, b), (0, 0, None)))
    a, b = np.divmod(np.arange(M * M), M); return np.stack([np.array(f(a, b, t)).reshape(M, M) for t in (0, 1)])

def run(A, seed, chains=4, n=15000):  # -> per chain: (top, r0, r1) samples
    mc = MCMC(DiscreteHMCGibbs(NUTS(model, init_strategy=init_to_value(values=dict(top=0, r=jnp.zeros(2, int), u=0.)))),
              num_warmup=500, num_samples=n, num_chains=chains, chain_method="sequential", progress_bar=False)
    mc.run(jax.random.PRNGKey(seed), A); z = mc.get_samples(group_by_chain=True); return np.array(z["top"]), np.array(z["r"])
