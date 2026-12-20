"""Bayesian EML symbolic regression: relaxed-Bernoulli gated EML trees, fit by SVI in NumPyro.

Tree of depth D: level d has 2^d eml nodes -> 2^(d+1) input slots. Each slot is
    slot = g * child + (1 - g) * (t * x + (1 - t) * 1)
g "expand this slot into a subtree" (levels above the bottom), prior P(g=1) = pi_d
t "terminal is x rather than 1",                                prior P(t=1) = 1/2
pi_d = prod_{l<=d} v_l, v_l ~ Beta(alpha, 1): stick-breaking cumulative shrinkage (IBP-style),
deeper expansions are a priori rarer -> Solomonoff-like prior on tree size.
Gates are relaxed Bernoulli: u ~ Logistic(logit p, 1), gate = sigmoid(u / temp); temp -> 0 gives
gate = 1[u > 0] ~ Bernoulli(p). Likelihood: y ~ N(a + b Re f(x), sigma), and b Im f(x) ~ N(0, sigma).
"""
import jax, jax.numpy as jnp, numpy as np, sympy as sp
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


def model(x, y, D, temp, alpha=1.0):
    pi = jnp.cumprod(numpyro.sample("v", dist.Beta(alpha, 1.0).expand([D - 1])))
    gate = lambda name, p, n: jax.nn.sigmoid(
        numpyro.sample(name, dist.Logistic(jnp.log(p / (1 - p)), 1.0).expand([n])) / temp)
    gs = [gate(f"g{d}", pi[d], 2 ** (d + 1)) for d in range(D - 1)] + [None]
    ts = [gate(f"t{d}", 0.5, 2 ** (d + 1)) for d in range(D)]
    f = jnp.nan_to_num(tree(gs, ts, x + 0j), nan=1e6, posinf=1e6, neginf=-1e6)
    a = numpyro.sample("a", dist.Normal(0, 10))
    b = numpyro.sample("b", dist.Normal(0, 10))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.sample("y", dist.Normal(a + b * f.real, sigma), obs=y)
    numpyro.sample("y_im", dist.Normal(b * f.imag, sigma), obs=jnp.zeros_like(y))


def fit(x, y, D, seed=0, restarts=16, steps=6000, lr=0.02, t_hi=1.0, t_lo=0.02, search=0.5,
        init="uniform", init_scale=0.5, checkpoints=1):
    """`restarts` parallel SVI runs (vmapped). Temperature: flat at t_hi for `search` of the steps,
    then t_hi*(t_lo/t_hi)^(s^2) hardening. Returns guide, params of shape (restarts, checkpoints, ...)
    saved at `checkpoints` evenly spaced points of each run, and losses (restarts, steps)."""
    init_fn = getattr(numpyro.infer, f"init_to_{init}")
    guide = autoguide.AutoNormal(model, init_loc_fn=init_fn, init_scale=init_scale)
    svi = SVI(model, guide, numpyro.optim.Adam(lr), Trace_ELBO())
    s = np.clip((np.linspace(0, 1, steps) - search) / (1 - search), 0, 1)
    temps = jnp.asarray(t_hi * (t_lo / t_hi) ** (s ** 2))

    def run(key):
        state = svi.init(key, x, y, D, temps[0])
        def chunk(st, Ts):
            st, loss = jax.lax.scan(lambda s_, T: svi.update(s_, x, y, D, T), st, Ts)
            return st, (svi.get_params(st), loss)
        _, (params, losses) = jax.lax.scan(chunk, state, temps.reshape(checkpoints, -1))
        return params, losses.reshape(-1)

    params, losses = jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(seed), restarts))
    return guide, params, np.asarray(losses)


def canonical(gs, ts, D):
    """Zero out bits that cannot affect the output, so equal trees get equal keys."""
    G = [[0] * 2 ** (d + 1) for d in range(D - 1)]
    T = [[0] * 2 ** (d + 1) for d in range(D)]
    def visit(d, i):  # node i of level d is live
        for k in (2 * i, 2 * i + 1):
            if d < D - 1 and gs[d][k]:
                G[d][k] = 1
                visit(d + 1, k)
            else:
                T[d][k] = int(ts[d][k])
    visit(0, 0)
    return tuple(map(tuple, G)) + tuple(map(tuple, T))


def snap(params, D, n=200, seed=1):
    """Discrete trees from every restart's AutoNormal guide: u ~ N(loc, scale), gate = 1[u > 0],
    canonicalize, count."""
    rng = np.random.default_rng(seed)
    names = [f"g{d}" for d in range(D - 1)] + [f"t{d}" for d in range(D)]
    loc, scale = ([np.asarray(params[k + p]).reshape(-1, 1, params[k + p].shape[-1]) for k in names]
                  for p in ("_auto_loc", "_auto_scale"))
    u = [m + s * rng.standard_normal((m.shape[0], n, m.shape[-1])) for m, s in zip(loc, scale)]
    bits = np.concatenate([v.reshape(-1, v.shape[-1]) > 0 for v in u], 1)
    rows, counts = np.unique(bits, axis=0, return_counts=True)
    cuts = np.cumsum([2 ** (d + 1) for d in range(D - 1)] + [2 ** (d + 1) for d in range(D)])[:-1]
    out = Counter()
    for r, c in zip(rows, counts):
        b = np.split(r, cuts)
        out[canonical(b[:D - 1], b[D - 1:], D)] += c
    return out


def score(key, D, x, y):
    """Laplace/BIC log evidence with a, b, sigma profiled out (same count for all trees, so dropped),
    plus a 2^-bits description-length prior. Residual includes b*Im f, as in the model."""
    f = np.asarray(key_tree(key, D, x))
    if not np.all(np.isfinite(f)):
        return -np.inf
    A = np.block([[np.ones((len(y), 1)), f.real[:, None]], [np.zeros((len(y), 1)), f.imag[:, None]]])
    rhs = np.concatenate([y, np.zeros_like(y)])
    rss = np.sum((rhs - A @ np.linalg.lstsq(A, rhs, rcond=None)[0]) ** 2)
    nodes = [1] + [sum(g) for g in key[:D - 1]]          # eml nodes per level
    bits = 2 * sum(nodes[:-1]) + 2 * sum(nodes) - sum(nodes[1:])  # g bits + t bits of live slots
    return -len(y) / 2 * np.log(rss / len(y) + 1e-300) - bits * np.log(2)


def posterior(params, x, y, D):
    """Approximate posterior over trees pooled from all restarts, ranked by score."""
    keys = list(snap(params, D))
    sc = np.array([score(k, D, np.asarray(x), np.asarray(y)) for k in keys])
    w = np.exp(sc - sc.max())
    order = np.argsort(-sc)
    return [(keys[i], w[i] / w.sum()) for i in order]


def key_tree(key, D, x):
    """Evaluate a snapped tree (complex)."""
    return jax.jit(tree)([jnp.asarray(k, float) for k in key[:D - 1]] + [None],
                [jnp.asarray(k, float) for k in key[D - 1:]], jnp.asarray(x) + 0j)


def to_sympy(key, D):
    X = sp.Symbol("x", positive=True)
    def node(d, i):
        def slot(k):
            if d < D - 1 and key[d][k]:
                return node(d + 1, k)
            return X if key[D - 1 + d][k] else sp.Integer(1)
        return sp.exp(slot(2 * i)) - sp.log(slot(2 * i + 1))
    return sp.simplify(node(0, 0))
