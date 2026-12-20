"""Wide Bayesian EML network in NumPyro (plate notation).

    y ~ StudentT(link^-1( a + sum_k z_k b_k Re T_k(x) ))        k = 1..K   (width)
    T_k = depth-D EML tree, eml(l, r) = exp(l) - ln(r)
    every slot of every tree = g * subtree + (1 - g) * leaf,    leaf in {1, x_1, ..., x_p}

Discrete choices, relaxed so SVI can take gradients (temp -> 0 makes them exact):
    subtree gate g  ~ Bernoulli(pi_d)  : g = 1[u > 0],  u ~ Logistic(logit pi_d, 1)
    term gate    z  ~ Bernoulli(q_k)   : same trick
    leaf choice     ~ Uniform(L)       : argmax of L iid Gumbel scores
Shrinkage priors (stick-breaking / cumulative shrinkage):
    depth: pi_d = prod_{l<=d} v_l, v_l ~ Beta(alpha, 1)   deeper subtrees less likely
    width: q_k  = prod_{j<=k} w_j, w_j ~ Beta(beta, 1)    later terms less likely (IBP)
"""
import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist

jax.config.update("jax_enable_x64", True)


def eml(l, r):
    return jnp.exp(jnp.clip(l.real, -300, 300) + 1j * l.imag) - jnp.log(r)


def forward(gs, ls, X):
    """gs[d]: (K, 2^(d+1)) subtree gates; ls[d]: (K, 2^(d+1), L) leaf weights; X: (N, p) -> T: (K, N)."""
    opts = jnp.concatenate([jnp.ones((X.shape[0], 1)), X], 1).T + 0j    # (L, N) leaf options
    T = None
    for d in reversed(range(len(ls))):                                  # bottom level up
        s = jnp.einsum("ksl,ln->ksn", ls[d], opts)                     # leaf value of each slot
        if T is not None:                                               # blend in the subtree below
            g = gs[d][..., None]
            s = jax.lax.complex(g * T.real + (1 - g) * s.real, g * T.imag + (1 - g) * s.imag)
        T = eml(s[:, 0::2], s[:, 1::2])                                 # (K, 2^d, N)
    return jnp.nan_to_num(T[:, 0], nan=1e6, posinf=1e6, neginf=-1e6)


def model(X, y, D=3, K=4, temp=1.0, link="id", alpha=1.0, beta=2.0):
    N, L = X.shape[0], X.shape[1] + 1
    gate = lambda site, p: jax.nn.sigmoid(numpyro.sample(site, dist.Logistic(jnp.log(p / (1 - p)), 1.0)) / temp)

    with numpyro.plate("depth", D - 1):
        pi = jnp.cumprod(numpyro.sample("v", dist.Beta(alpha, 1.0)))     # P(expand slot at level d)

    with numpyro.plate("term", K, dim=-2):
        q = jnp.cumprod(numpyro.sample("w", dist.Beta(beta, 1.0)), axis=0)   # P(term k included)
        z = gate("z", q)                                                # (K, 1)
        b = numpyro.sample("b", dist.Normal(0.0, 10.0))                 # (K, 1)
        gs, ls = [], []
        for d in range(D):
            with numpyro.plate(f"slot{d}", 2 ** (d + 1), dim=-1):
                gs.append(gate(f"g{d}", pi[d]) if d < D - 1 else None)
                score = numpyro.sample(f"leaf{d}", dist.Gumbel(0.0, 1.0).expand([L]).to_event(1))
                ls.append(jax.nn.softmax(score / temp, -1))             # (K, 2^(d+1), L)

    T = forward(gs, ls, X)                                              # (K, N)
    a = numpyro.sample("a", dist.Normal(0.0, 10.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    with numpyro.plate("data", N):
        mu = a + (z * b * T.real).sum(0)
        target = y if link == "id" else jnp.log(y)
        numpyro.sample("y", dist.StudentT(4.0, mu, sigma), obs=target)
        numpyro.sample("im", dist.StudentT(4.0, (z * b * T.imag).sum(0), sigma), obs=jnp.zeros(N))
