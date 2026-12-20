"""Bayesian EML symbolic regression: relaxed-Bernoulli gated EML trees, fit by SVI in NumPyro.

Tree of depth D: level d has 2^d eml nodes -> 2^(d+1) input slots. Each slot is
    slot = g * child + (1 - g) * (t * x + (1 - t) * 1)
g "expand this slot into a subtree" (levels above the bottom), prior P(g=1) = pi_d
t "terminal is x rather than 1",                                prior P(t=1) = 1/2
pi_d = prod_{l<=d} v_l, v_l ~ Beta(alpha, 1): stick-breaking cumulative shrinkage (IBP-style).
Gates are relaxed Bernoulli: u ~ Logistic(logit p, 1), gate = sigmoid(u / temp); temp -> 0 gives
gate = 1[u > 0] ~ Bernoulli(p). Likelihood: y ~ StudentT(nu, a + b Re f(x), sigma), b Im f(x) ~ same
(heavy tails keep exploding soft trees from swamping the ELBO). After SVI, every saved guide is
snapped to discrete trees, which are scored exactly -> approximate posterior over trees.
"""
import functools, jax, jax.numpy as jnp, numpy as np, sympy as sp
import numpyro, numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, autoguide
from collections import Counter

jax.config.update("jax_enable_x64", True)
CLIP = 300.0  # cap on Re(exp argument)


def eml(l, r):
    return jnp.exp(jnp.clip(l.real, -CLIP, CLIP) + 1j * l.imag) - jnp.log(r)


def tree(gs, ts, x):
    """gs[d], ts[d]: gate values for level d, shape (2^(d+1),); gs[D-1] is unused. x complex."""
    child = None
    for d in reversed(range(len(ts))):
        t = ts[d][:, None]
        inp = t * x + (1 - t)
        if child is not None:
            g = gs[d][:, None]  # blend re/im separately with real gates
            inp = g * child.real + (1 - g) * inp.real + 1j * (g * child.imag + (1 - g) * inp.imag)
        child = eml(inp[0::2], inp[1::2])
    return child[0]


def model(x, y, D, temp, nu=4.0, alpha=1.0):
    pi = jnp.cumprod(numpyro.sample("v", dist.Beta(alpha, 1.0).expand([D - 1])))
    gate = lambda name, p, n: jax.nn.sigmoid(
        numpyro.sample(name, dist.Logistic(jnp.log(p / (1 - p)), 1.0).expand([n])) / temp)
    gs = [gate(f"g{d}", pi[d], 2 ** (d + 1)) for d in range(D - 1)] + [None]
    ts = [gate(f"t{d}", 0.5, 2 ** (d + 1)) for d in range(D)]
    f = jnp.nan_to_num(tree(gs, ts, x + 0j), nan=1e6, posinf=1e6, neginf=-1e6)
    a, b = numpyro.sample("a", dist.Normal(0, 10)), numpyro.sample("b", dist.Normal(0, 10))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.sample("y", dist.StudentT(nu, a + b * f.real, sigma), obs=y)
    numpyro.sample("y_im", dist.StudentT(nu, b * f.imag, sigma), obs=jnp.zeros_like(y))


@functools.lru_cache  # repeated fits with the same settings skip compilation
def compiled_fit(D, restarts, steps, lr, t_hi, t_lo, search, init_scale, checkpoints, nu):
    guide = autoguide.AutoNormal(model, init_scale=init_scale)
    svi = SVI(model, guide, numpyro.optim.Adam(lr), Trace_ELBO())
    s = np.clip((np.linspace(0, 1, steps) - search) / (1 - search), 0, 1)
    temps = jnp.asarray(t_hi * (t_lo / t_hi) ** (s ** 2)).reshape(checkpoints, -1)

    def run(key, x, y):
        def chunk(st, Ts):  # `steps / checkpoints` SVI steps, then save the guide's params
            st, loss = jax.lax.scan(lambda s_, T: svi.update(s_, x, y, D, T, nu), st, Ts)
            return st, (svi.get_params(st), loss)
        _, (params, losses) = jax.lax.scan(chunk, svi.init(key, x, y, D, t_hi, nu), temps)
        return params, losses.reshape(-1)
    return jax.jit(jax.vmap(run, in_axes=(0, None, None)))


def fit(x, y, D, seed=0, restarts=32, steps=1000, lr=0.02, t_hi=1.0, t_lo=0.02, search=0.5,
        init_scale=2.0, checkpoints=10, nu=4.0):
    """`restarts` vmapped SVI runs. Temperature flat at t_hi for `search` of the steps, then
    t_hi*(t_lo/t_hi)^(s^2). Returns AutoNormal params (restarts, checkpoints, ...), losses."""
    run = compiled_fit(D, restarts, steps, lr, t_hi, t_lo, search, init_scale, checkpoints, nu)
    params, losses = run(jax.random.split(jax.random.PRNGKey(seed), restarts), jnp.asarray(x), jnp.asarray(y))
    return params, np.asarray(losses)


def canonical(bits, D):
    """bits = [g0..g_{D-2}, t0..t_{D-1}]. Zero out bits that cannot affect the output -> tuple key."""
    key = [[0] * len(b) for b in bits]
    def visit(d, i):  # node i of level d is live
        for k in (2 * i, 2 * i + 1):
            if d < D - 1 and bits[d][k]:
                key[d][k] = 1
                visit(d + 1, k)
            else:
                key[D - 1 + d][k] = int(bits[D - 1 + d][k])
    visit(0, 0)
    return tuple(map(tuple, key))


def snap(params, D, n=200, seed=1):
    """Discrete trees from every saved guide: u ~ N(loc, scale), gate = 1[u > 0]; canonical counts."""
    names = [f"g{d}" for d in range(D - 1)] + [f"t{d}" for d in range(D)]
    loc, sd = (np.concatenate([np.asarray(params[k + p]).reshape(-1, 2 ** (int(k[1:]) + 1)) for k in names], 1)
               for p in ("_auto_loc", "_auto_scale"))
    eps = np.random.default_rng(seed).standard_normal((len(loc), n, loc.shape[1]))
    rows, counts = np.unique((loc[:, None] + sd[:, None] * eps > 0).reshape(-1, loc.shape[1]), axis=0,
                             return_counts=True)
    out, cuts = Counter(), np.cumsum([2 ** (int(k[1:]) + 1) for k in names])[:-1]
    for r, c in zip(rows, counts):
        out[canonical(np.split(r, cuts), D)] += c
    return out


def posterior(params, x, y, D):
    """Pool snapped trees from all restarts and checkpoints and score each exactly: Gaussian log
    evidence with a, b, sigma profiled out (BIC; same parameter count for every tree, so the penalty
    cancels), residual including b Im f, plus a 2^-bits description-length prior on live gates."""
    keys = list(snap(params, D))
    padded = keys + keys[:1] * (2 ** int(np.ceil(np.log2(len(keys)))) - len(keys))  # few jit shapes
    K = [jnp.asarray([k[j] for k in padded], float) for j in range(2 * D - 1)]
    f = np.asarray(VTREE(K[:D - 1] + [None], K[D - 1:], jnp.asarray(x) + 0j))[:len(keys)]
    with np.errstate(all="ignore"):
        fr, fi, yc = f.real - f.real.mean(1, keepdims=True), f.imag, y - y.mean()
        b = (fr * yc).sum(1) / np.maximum((fr ** 2 + fi ** 2).sum(1), 1e-300)
        rss = ((yc - b[:, None] * fr) ** 2).sum(1) + b ** 2 * (fi ** 2).sum(1)
    nodes = np.stack([np.ones(len(keys))] + [np.asarray(k)[:len(keys)].sum(1) for k in K[:D - 1]], 1)
    bits = 2 * nodes[:, :-1].sum(1) + 2 * nodes.sum(1) - nodes[:, 1:].sum(1)  # live g bits + t bits
    sc = np.where(np.isfinite(rss), -len(y) / 2 * np.log(rss / len(y) + 1e-300) - bits * np.log(2), -np.inf)
    w = np.exp(sc - sc.max())
    return [(keys[i], w[i] / w.sum()) for i in np.argsort(-sc)]


VTREE = jax.jit(jax.vmap(tree, (0, 0, None)))  # evaluate a batch of snapped trees
key_tree = lambda key, D, x: VTREE([jnp.asarray([k], float) for k in key[:D - 1]] + [None],
                                   [jnp.asarray([k], float) for k in key[D - 1:]], jnp.asarray(x) + 0j)[0]


def to_sympy(key, D):
    X = sp.Symbol("x", positive=True)
    def node(d, i):
        slot = lambda k: node(d + 1, k) if d < D - 1 and key[d][k] else (X if key[D - 1 + d][k] else 1)
        return sp.exp(slot(2 * i)) - sp.log(slot(2 * i + 1))
    return sp.simplify(node(0, 0))
