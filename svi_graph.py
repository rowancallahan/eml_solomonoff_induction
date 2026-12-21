"""SVI version of the SAME graph model as graph_eml.py (same layers, sources, unaries, ops, priors), in NumPyro with plates.
  for layer l:  plate("layer_l_nodes", W_l):  op ~ RelaxedOneHotCategorical(T, prior logits)
                    plate("slot", 2):         (source, unary) ~ RelaxedOneHotCategorical(T, prior logits over the layer's alternatives)
  plate("roots", K):  root ~ RelaxedOneHotCategorical(T, ...),  z_k ~ RelaxedBernoulli(T, 2^-k),  b_k ~ N(0, sd(y))
  plate("data", N):   y ~ N(a + sum_k z_k b_k root_k, sigma)   (Poisson with log link and offset: fam="poisson")
Guide: mean-field relaxed categoricals with free logits (the same family), Normal b, a, LogNormal sigma; temperature annealed.
Snap = argmax logits -> a discrete graph_eml state (initializer for the MCMC, or the SVI answer).
Source dropout (`m`): each step every slot sees a random subset of m alternatives (plus the current argmax). The restricted
softmax is a BIASED estimator of the full relaxed ELBO gradient (it is the gradient of the ELBO of a smaller model in which
the other alternatives are absent); it is a heuristic for very wide inputs, not an unbiased subsampling estimator."""
import numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
import graph_eml as G
jax.config.update("jax_enable_x64", True)
SAFE = lambda v: jnp.clip(jnp.where(jnp.isfinite(v), v, 0.), -1e6, 1e6)
UJ = (lambda v: v, lambda v: jnp.log(jnp.abs(v) + 1e-9), lambda v: jnp.exp(jnp.clip(v, -50, 50)), lambda v: v * v, lambda v: jnp.sqrt(jnp.abs(v)),
      lambda v: 1 / jnp.where(jnp.abs(v) < 1e-6, 1e-6, v), lambda v: -v, jnp.sin, jnp.cos)
OJ = (lambda a, b: jnp.exp(jnp.clip(a, -50, 50)) - jnp.log(jnp.abs(b) + 1e-9), jnp.add, jnp.subtract, jnp.multiply,
      lambda a, b: a / jnp.where(jnp.abs(b) < 1e-6, 1e-6, b))

class Concrete(dist.Distribution):  # relaxed one-hot categorical (Maddison et al. 2017; Jang et al. 2017), density on the simplex
    support = dist.constraints.simplex; reparametrized_params = ["logits"]
    def __init__(s, T, logits, validate_args=None):
        s.T, s.logits = T, logits - jax.scipy.special.logsumexp(logits, -1, keepdims=True)
        super().__init__(batch_shape=jnp.shape(logits)[:-1], event_shape=jnp.shape(logits)[-1:], validate_args=validate_args)
    def sample(s, key, sample_shape=()):
        gmb = jax.random.gumbel(key, sample_shape + s.batch_shape + s.event_shape); return jax.nn.softmax((s.logits + gmb) / s.T, -1)
    def log_prob(s, x):
        n, lx = x.shape[-1], jnp.log(jnp.clip(x, 1e-30)); a = s.logits - s.T * lx
        return jax.scipy.special.gammaln(n) + (n - 1) * jnp.log(s.T) + (a - lx).sum(-1) - n * jax.scipy.special.logsumexp(a, -1)
dist.RelaxedOneHotCategorical = Concrete

def tables(g):  # alternative tables of a graph_eml.Graph (shared parametrization)
    return [(jnp.asarray(src), jnp.asarray(u), jnp.asarray(lp)) for src, u, lp, _ in g.alts]

def altvals(vals, src, u):  # values of alternatives (source, unary): (A, N)
    v = vals[src]; return SAFE(sum(jnp.where((u == k)[:, None], UJ[k](v), 0.) for k in range(G.NU)))

def model(V0, y, T, tab, widths, K, sub, fam="gaussian", offset=0.):
    vals, ys = V0, jnp.std(y) if fam == "gaussian" else 1.
    for l, w in enumerate(widths):
        src, u, lp = tab[l]; idx = sub[l]
        with numpyro.plate(f"layer{l}_nodes", w, dim=-1):
            op = numpyro.sample(f"op{l}", dist.RelaxedOneHotCategorical(T, logits=jnp.asarray(G.LPO)))  # (w, 5)
            with numpyro.plate("slot", 2, dim=-2):
                c = numpyro.sample(f"slot{l}", dist.RelaxedOneHotCategorical(T, logits=lp[idx]))     # (2, w, m)
        S = jnp.einsum("kwa,an->kwn", c, altvals(vals, src[idx], u[idx]))
        node = SAFE(sum(op[:, j, None] * OJ[j](S[0], S[1]) for j in range(5)))
        vals = jnp.concatenate([vals, node])
    src, u, lp = tab[-1]; idx = sub[-1]
    with numpyro.plate("roots", K):
        r = numpyro.sample("root", dist.RelaxedOneHotCategorical(T, logits=lp[idx]))
        z = numpyro.sample("z", dist.RelaxedBernoulliLogits(T, jnp.log(.5) * jnp.arange(1, K + 1) - jnp.log1p(-.5 ** jnp.arange(1, K + 1))))
        b = numpyro.sample("b", dist.Normal(0., ys))
    F = r @ altvals(vals, src[idx], u[idx]); F = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9)
    a = numpyro.sample("a", dist.Normal(jnp.mean(y) if fam == "gaussian" else 0., 10 * ys)); eta = a + (z * b) @ F
    sd = 1. if fam == "poisson" else numpyro.sample("s", dist.LogNormal(jnp.log(ys) - 1, 1.))
    with numpyro.plate("data", len(y)):
        numpyro.sample("y", dist.Poisson(jnp.exp(jnp.clip(eta + offset, -30, 30))) if fam == "poisson" else dist.Normal(eta, sd), obs=y)

def guide(V0, y, T, tab, widths, K, sub, fam="gaussian", offset=0.):
    for l, w in enumerate(widths):
        with numpyro.plate(f"layer{l}_nodes", w, dim=-1):
            numpyro.sample(f"op{l}", dist.RelaxedOneHotCategorical(T, logits=numpyro.param(f"q_op{l}", jnp.zeros((w, 5)))))
            with numpyro.plate("slot", 2, dim=-2):
                numpyro.sample(f"slot{l}", dist.RelaxedOneHotCategorical(T, logits=numpyro.param(f"q_slot{l}", jnp.tile(tab[l][2], (2, w, 1)))[:, :, sub[l]]))
    with numpyro.plate("roots", K):
        numpyro.sample("root", dist.RelaxedOneHotCategorical(T, logits=numpyro.param("q_root", jnp.tile(tab[-1][2], (K, 1)))[:, sub[-1]]))
        numpyro.sample("z", dist.RelaxedBernoulliLogits(T, numpyro.param("q_z", jnp.zeros(K))))
        numpyro.sample("b", dist.Normal(numpyro.param("q_b", jnp.zeros(K)), numpyro.param("q_bs", .1 * jnp.ones(K), constraint=dist.constraints.positive)))
    numpyro.sample("a", dist.Normal(numpyro.param("q_a", 0.), numpyro.param("q_as", .1, constraint=dist.constraints.positive)))
    if fam != "poisson": numpyro.sample("s", dist.LogNormal(numpyro.param("q_s", 0.), numpyro.param("q_ss", .1, constraint=dist.constraints.positive)))

def fit(g, y, steps=3000, K=None, m=None, lr=.05, T0=2., T1=.1, seed=0, fam="gaussian", offset=0.):
    """SVI on graph g's layout; returns (discrete state for graph_eml, params, seconds per step). m: dropout subset size per layer."""
    import time
    tab, widths = tables(g), list(np.bincount(g.lay)); K = K or g.kmax; V0 = jnp.asarray(g.base); yj = jnp.asarray(y, float)
    svi = SVI(model, guide, numpyro.optim.Adam(lr), Trace_ELBO()); rng = np.random.default_rng(seed)
    full = [jnp.arange(len(t[0])) for t in tab]; draw = lambda: full if m is None else [jnp.asarray(np.sort(rng.choice(len(t[0]), min(m, len(t[0])), replace=False))) for t in tab]
    sub = draw(); st = svi.init(jax.random.PRNGKey(seed), V0, yj, T0, tab, widths, K, sub, fam, offset)
    upd = jax.jit(svi.update, static_argnums=(5, 6, 8)) if m is None else svi.update; t0 = time.time()
    for i in range(steps):
        T = T0 * (T1 / T0) ** (i / steps); sub = sub if m is None else draw()
        st, loss = upd(st, V0, yj, T, tab, tuple(widths), K, sub, fam, offset) if m is None else svi.update(st, V0, yj, T, tab, widths, K, sub, fam, offset)
    P = svi.get_params(st); sec = (time.time() - t0) / steps
    op = np.concatenate([np.argmax(P[f"q_op{l}"], -1) for l in range(len(widths))])
    sl = np.concatenate([np.stack([np.stack([np.asarray(tab[l][0])[np.argmax(P[f"q_slot{l}"][k], -1)], np.asarray(tab[l][1])[np.argmax(P[f"q_slot{l}"][k], -1)]], -1)
                                   for k in (0, 1)], 1) for l in range(len(widths))])
    ri = np.argmax(P["q_root"], -1); keep = np.asarray(P["q_z"]) > 0; keep[np.argmax(P["q_z"])] = True
    R = list(dict.fromkeys((int(tab[-1][0][i]), int(tab[-1][1][i])) for i, k in zip(ri, keep) if k))
    return (op, sl, R), P, sec
