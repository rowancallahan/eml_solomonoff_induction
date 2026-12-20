"""The EML-SVI model of eml_svi.py read as a neural network (derivation: notes/nn_parallel.md).

1. The same network twice: the NumPyro model (eml_svi.model + AutoNormal) and a plain JAX loss
   = StudentT NLL (data) + gate penalty sum_g [log q(u_g) - log Logistic(u_g; logit p_d, 1)]
   + weight decay on the head (a, b ~ N(0,10)) + prior terms for sigma and the stick weights v.
   Checks: (a) plain loss == SVI loss for the same noise draw (exact); (b) MC means agree with
   Trace_ELBO(num_particles); (c) the MC gate penalty equals its Gauss-Hermite closed form.
2. "Dropout" reading: the per-gate cost of switching a slot ON is ~ -logit p_d, which grows with depth.
3. NN -> symbolic: train an MLP, distill its predictions into EML trees with the exact enumerator.
usage: python nn_parallel.py
"""
import jax, jax.numpy as jnp, numpy as np
from jax.scipy.stats import norm, t as student_t
from scipy.special import logsumexp
from numpyro.infer import SVI, Trace_ELBO, autoguide
from numpyro.handlers import seed, substitute, trace
import numpyro.optim
from numpyro.distributions import biject_to, constraints
import eml_svi as E, bench as B, baselines as BL

D, NU, ALPHA, TEMP = 3, 4.0, 1.0, 0.3
rng = np.random.default_rng(0)
x = rng.uniform(B.LO, B.HI, B.N)
y = 1.0 + 2.0 * (np.log(x) - np.log(x).mean()) / np.log(x).std() + rng.normal(0, B.NOISE, B.N)
GATES = [f"g{d}" for d in range(D - 1)] + [f"t{d}" for d in range(D)]
softplus, lsig = jax.nn.softplus, jax.nn.log_sigmoid
SUPPORT = {"v": constraints.unit_interval, "sigma": constraints.positive}


# ---------------------------------------------------------------- plain JAX loss (no NumPyro)
def gate_logits(v):  # prior logit of each gate: g at level d -> logit(prod_{l<=d} v_l); t -> logit(1/2) = 0
    pi = jnp.cumprod(v)
    return {**{f"g{d}": jnp.log(pi[d] / (1 - pi[d])) for d in range(D - 1)}, **{f"t{d}": 0.0 for d in range(D)}}


def neg_log_logistic(u, m):  # -log Logistic(u; m, 1) = softplus(u - m) + softplus(m - u)
    return softplus(u - m) + softplus(m - u)


def plain_loss(P, z, temp=TEMP):
    """NN loss at unconstrained latents z (z = loc + scale * eps). Returns (total, parts)."""
    v, sigma, a, b = jax.nn.sigmoid(z["v"]), jnp.exp(z["sigma"]), z["a"], z["b"]
    gs = [jax.nn.sigmoid(z[f"g{d}"] / temp) for d in range(D - 1)] + [None]   # "activations" of the gates
    ts = [jax.nn.sigmoid(z[f"t{d}"] / temp) for d in range(D)]
    f = jnp.nan_to_num(E.tree(gs, ts, x + 0j), nan=1e6, posinf=1e6, neginf=-1e6)
    nll = -(student_t.logpdf(y, NU, a + b * f.real, sigma).sum() + student_t.logpdf(0.0, NU, b * f.imag, sigma).sum())
    lq = lambda k: norm.logpdf(z[k], P[k + "_auto_loc"], P[k + "_auto_scale"]).sum()
    m = gate_logits(v)
    gate_pen = sum(lq(k) + neg_log_logistic(z[k], m[k]).sum() for k in GATES)
    head = lq("a") + lq("b") - norm.logpdf(a, 0, 10) - norm.logpdf(b, 0, 10)          # L2 weight decay a^2/200
    s_pen = lq("sigma") - (jnp.log(2) + norm.logpdf(sigma, 0, 1) + z["sigma"])        # HalfNormal + log-Jacobian
    # v ~ Beta(alpha, 1) in logit space: log p = log alpha + alpha log v + log(1 - v) (incl. Jacobian)
    v_pen = lq("v") - (jnp.log(ALPHA) + ALPHA * lsig(z["v"]) + lsig(-z["v"])).sum()
    parts = dict(nll=nll, gate=gate_pen, head=head, sigma=s_pen, stick=v_pen)
    return sum(parts.values()), parts


def gate_kl_closed(P, v, n=64):
    """sum_g KL(N(mu,s) || Logistic(m,1)) by Gauss-Hermite: -H[N] + E_N[softplus(u-m) + softplus(m-u)]."""
    h, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum()
    m, tot = gate_logits(v), 0.0
    for k in GATES:
        mu, s = P[k + "_auto_loc"], P[k + "_auto_scale"]
        u = mu[..., None] + s[..., None] * h
        tot += (-0.5 * jnp.log(2 * jnp.pi * jnp.e * s ** 2) + (neg_log_logistic(u, m[k]) * w).sum(-1)).sum()
    return tot


# ---------------------------------------------------------------- the NumPyro side
guide = autoguide.AutoNormal(E.model, init_scale=2.0)
svi = SVI(E.model, guide, numpyro.optim.Adam(0.02), Trace_ELBO())
args = (jnp.asarray(x), jnp.asarray(y), D, TEMP, NU, ALPHA)
st = svi.init(jax.random.PRNGKey(0), *args)
st, _ = jax.lax.scan(lambda s_, _: svi.update(s_, *args), st, None, length=300)  # short fit: non-trivial params
P = svi.get_params(st)


def guide_latents(key):  # the unconstrained draw Trace_ELBO makes for this key (it seeds the guide with split[1])
    tr = trace(seed(substitute(guide, P), jax.random.split(key)[1])).get_trace(*args)
    site = lambda k: tr[k]["value"]
    return {k: biject_to(SUPPORT[k]).inv(site(k)) if k in SUPPORT else site(k) for k in ["v", "sigma", "a", "b"] + GATES}


# (a) exact agreement for one noise draw
for i in range(3):
    key = jax.random.PRNGKey(100 + i)
    svi_loss = Trace_ELBO().loss(key, P, E.model, guide, *args)
    pl, parts = plain_loss(P, guide_latents(key))
    print(f"draw {i}: SVI loss {float(svi_loss):.6f}  plain loss {float(pl):.6f}  "
          + " ".join(f"{k}={float(v):.2f}" for k, v in parts.items()))
    assert abs(float(svi_loss) - float(pl)) < 1e-6 * max(1.0, abs(float(pl)))

# (b) MC means: plain loss with our own eps vs Trace_ELBO(num_particles=M)
M = 4000
locs = {k: P[k + "_auto_loc"] for k in ["v", "sigma", "a", "b"] + GATES}
eps = {k: jax.random.normal(jax.random.PRNGKey(7 + j), (M,) + jnp.shape(l)) for j, (k, l) in enumerate(locs.items())}
zs = {k: locs[k] + P[k + "_auto_scale"] * eps[k] for k in locs}
tot, parts = jax.vmap(lambda z: plain_loss(P, z))(zs)
svi_M = float(Trace_ELBO(num_particles=M).loss(jax.random.PRNGKey(1), P, E.model, guide, *args))
se = float(tot.std()) / np.sqrt(M)
print(f"MC (M={M}): plain {float(tot.mean()):.3f} +- {se:.3f}   Trace_ELBO {svi_M:.3f}")
assert abs(float(tot.mean()) - svi_M) < 5 * np.sqrt(2) * se

# (c) gate penalty: MC vs closed form (quadrature), at the guide's median v
v_med = jax.nn.sigmoid(P["v_auto_loc"])
zs_v = {**zs, "v": jnp.broadcast_to(P["v_auto_loc"], zs["v"].shape)}
mc_gate = jax.vmap(lambda z: plain_loss(P, z)[1]["gate"])(zs_v)
cf = float(gate_kl_closed(P, v_med))
print(f"gate penalty: MC {float(mc_gate.mean()):.3f} +- {float(mc_gate.std()) / np.sqrt(M):.3f}   closed form {cf:.3f}")
assert abs(float(mc_gate.mean()) - cf) < 5 * float(mc_gate.std()) / np.sqrt(M)

# ---------------------------------------------------------------- 2. L0 / dropout reading
# Switching a gate from OFF (mu << 0) to ON (mu >> 0) with q nearly deterministic changes the exact Bernoulli
# KL from -log(1-p) to -log p, i.e. costs lambda_d = -logit(p_d) nats: an L0 penalty growing with depth.
# Under the prior mean of v (E v = alpha/(alpha+1)) and at the fitted guide median:
for lab, v in [("prior E[v], d=0..5", jnp.full(6, ALPHA / (ALPHA + 1))), ("guide median v", v_med)]:
    pi = jnp.cumprod(v); lam = [float(jnp.log((1 - p) / p)) for p in pi]
    print(f"L0 strength per ON gate ({lab}):", " ".join(f"d={d}: {l:.2f}" for d, l in enumerate(lam)))
    assert all(np.diff(lam) >= 0), "cumulative shrinkage => penalty non-decreasing in depth"
# The continuous u-space KL is NOT a pure L0: it keeps growing ~|mu - m| past the threshold (L1 on the logit).
s0 = 0.3
kl1 = lambda mu, m: float(gate_kl_closed({"g0_auto_loc": jnp.array([mu]), "g0_auto_scale": jnp.array([s0]),
                                          **{k + s: jnp.zeros(1) + (1.0 if s.endswith("scale") else 0.0)
                                             for k in GATES[1:] for s in ("_auto_loc", "_auto_scale")}},
                                         jnp.array([jax.nn.sigmoid(m)] * (D - 1))))
m = -2.0
print("u-space KL vs mu (m=-2, s=0.3):", " ".join(f"{mu:+.0f}:{kl1(mu, m) - kl1(m, m):.2f}" for mu in (-4, 0, 2, 4, 8)))

# ---------------------------------------------------------------- 3. NN -> symbolic distillation
def mlp_fit(xs, ys, steps=4000, lr=3e-3, width=32):
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    p = [(jax.random.normal(k[0], (1, width)), jnp.zeros(width)),
         (jax.random.normal(k[1], (width, width)) / np.sqrt(width), jnp.zeros(width)),
         (jax.random.normal(k[2], (width, 1)) / np.sqrt(width), jnp.zeros(1))]
    def net(p, x_):
        h = x_[:, None]
        for W, c in p[:-1]:
            h = jnp.tanh(h @ W + c)
        return (h @ p[-1][0] + p[-1][1])[:, 0]
    loss = lambda p: jnp.mean((net(p, xs) - ys) ** 2)
    zero = jax.tree.map(jnp.zeros_like, p)
    def step(c, i):  # Adam
        p, m1, m2 = c; g = jax.grad(loss)(p)
        m1 = jax.tree.map(lambda a, b: .9 * a + .1 * b, m1, g); m2 = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, m2, g)
        p = jax.tree.map(lambda q, a, b: q - lr * (a / (1 - .9 ** (i + 1))) / (jnp.sqrt(b / (1 - .999 ** (i + 1))) + 1e-8), p, m1, m2)
        return (p, m1, m2), None
    p = jax.lax.scan(step, (p, zero, zero), jnp.arange(steps))[0][0]
    return lambda x_: np.asarray(net(p, jnp.asarray(x_)))


grid = np.linspace(B.LO, B.HI, B.N)
for name, f in [("ln(x)", np.log), ("x^2", np.square)]:
    ys = 1.0 + 2.0 * (f(x) - f(x).mean()) / f(x).std() + rng.normal(0, B.NOISE, B.N)
    net = mlp_fit(jnp.asarray(x), jnp.asarray(ys))
    yt = net(grid)                                   # the "teacher" signal: MLP predictions on a grid
    for Dd in (3, 4):
        lpost, lp, sizes = BL.enumerate_posterior(grid, yt[:, None], Dd)
        post = lpost[:, 0] - logsumexp(lpost[:, 0]); i = int(np.argmax(post))
        key = BL.decode(i, Dd, sizes, Dd)
        fh = np.asarray(E.key_tree(key, Dd, grid)).real
        A = np.stack([np.ones_like(grid), fh], 1); coef = np.linalg.lstsq(A, f(grid), rcond=None)[0]
        rel = np.abs(A @ coef - f(grid)).max() / np.abs(f(grid)).max()
        print(f"MLP({name}) -> EML D={Dd}: MAP {E.to_sympy(key, Dd)}  p={np.exp(post[i]):.2f}  "
              f"exact={B.recovered(key, Dd, f)}  max rel err of best a+b*tree vs true f: {rel:.1e}")
        if name == "ln(x)" and Dd == 3:  # at D=4 the MLP's systematic error (not iid noise) can pick a wrong tree
            assert B.recovered(key, Dd, f), "ln x has a depth-3 tree; the distilled MAP should be it"
