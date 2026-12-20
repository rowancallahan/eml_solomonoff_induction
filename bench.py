"""Benchmark: y = a + b f(x) + noise for f with known EML trees; does the top snapped tree recover f?"""
import sys, time, json
import numpy as np, jax, jax.numpy as jnp
from eml_svi import fit, snap, posterior, to_sympy, key_tree


def tree_target(key):
    """Target given by an EML tree key (random trees, 7-11 nodes, chosen so that every single-bit
    neighbour differs from the target by > 4x the noise after an affine refit: locally identifiable)."""
    return lambda x: np.asarray(key_tree(key, len(key) // 2 + 1, x)).real


# name: (f, minimal depth of an exact EML tree up to affine a + b f)
TARGETS = {
    "exp(x)":      (np.exp, 1),                          # eml(x,1)
    "e-ln(x)":     (lambda x: np.e - np.log(x), 1),      # eml(1,x)
    "exp(x)-ln(x)": (lambda x: np.exp(x) - np.log(x), 1),  # eml(x,x)
    "x":           (lambda x: x, 2),                     # eml(1, eml(x,1)) = e - x
    "1/x":         (lambda x: 1 / x, 2),                 # eml(eml(1,x),1) = e^e / x
    "exp(exp(x))": (lambda x: np.exp(np.exp(x)), 2),     # eml(eml(x,1),1)
    "ln(x)":       (np.log, 3),                          # eml(1, eml(eml(1,x),1))
    "exp(-x)":     (lambda x: np.exp(-x), 3),            # eml(eml(1, eml(x,1)), 1)
    "ln(e-ln(x))": (lambda x: np.log(np.e - np.log(x)), 4),  # ln(z), z = eml(1,x)
    "exp(-exp(x))": (lambda x: np.exp(-np.exp(x)), 4),   # exp(-z), z = eml(x,1)
    "T4a (7 nodes)": (tree_target(((0, 1), (0, 0, 1, 1), (0, 0, 0, 0, 0, 1, 1, 1), (1, 0), (0, 0, 0, 0),
                                   (0, 0, 0, 0, 1, 0, 0, 0), (0,) * 12 + (1, 0, 1, 0))), 4),
    "T4b (8 nodes)": (tree_target(((1, 1), (0, 1, 0, 1), (0, 0, 1, 0, 0, 0, 1, 1), (0, 0), (0, 0, 1, 0),
                                   (0,) * 8, (0, 0, 0, 0, 1) + (0,) * 7 + (1, 0, 1, 1))), 4),
    "T4c (9 nodes)": (tree_target(((1, 1), (0, 1, 1, 1), (0, 0, 1, 0, 0, 1, 0, 1), (0, 0), (0, 0, 0, 0),
                                   (0, 0, 0, 1, 0, 0, 1, 0), (0,) * 11 + (1, 0, 0, 0, 0))), 4),
    "T5a (10 nodes)": (tree_target(((1, 0), (1, 1, 0, 0), (0, 1, 0, 1, 0, 0, 0, 0), (0, 0, 1, 1, 0, 0, 1, 1) + (0,) * 8,
                                    (0, 1), (0,) * 4, (1,) + (0,) * 7, (0,) * 16,
                                    (0, 0, 0, 0, 1, 0, 0, 1) + (0,) * 7 + (1,) + (0,) * 16)), 5),
    "T5b (11 nodes)": (tree_target(((1, 1), (0, 1, 1, 0), (0, 0, 1, 0, 0, 1, 0, 0), (0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0),
                                    (0, 0), (1, 0, 0, 0), (0, 0, 0, 1, 1, 0, 0, 0), (0,) * 16,
                                    (0,) * 8 + (1, 0, 0, 1) + (0,) * 8 + (1, 0, 0, 1) + (0,) * 8)), 5),
}
# random D=5 trees for vi_discrete.py (9-13 nodes, use level 4, real/finite on [LO,HI]; every live 1-bit neighbour
# misfits 2 f/std(f) by max-abs > 4 NOISE after affine refit), drawn with g ~ Bern(.62/.7), t ~ Bern(.5), rng 12345
TARGETS.update({
    "T5c (9 nodes)": (tree_target(((1, 0), (1, 1, 0, 0), (0, 0, 1, 1, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0, 1, 1) + (0,) * 8, (0, 1),
                                   (0,) * 4, (1,) + (0,) * 7, (0,) * 5 + (1,) + (0,) * 10, (0,) * 8 + (1, 0, 0, 0, 1, 1, 1) + (0,) * 17)), 5),
    "T5d (10 nodes)": (tree_target(((1, 1), (1, 1, 0, 0), (1, 0, 0, 1, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0, 1, 1) + (0,) * 8, (0, 0),
                                    (0, 0, 0, 1), (0,) * 8, (1,) + (0,) * 15, (0, 0, 1, 1) + (0,) * 11 + (1,) + (0,) * 16)), 5),
    "T5e (13 nodes)": (tree_target(((1, 1), (1, 0, 1, 1), (1, 1, 0, 0, 1, 0, 0, 0), (0, 1, 1, 1, 0, 0, 0, 0, 0, 1) + (0,) * 6,
                                    (0, 0), (0,) * 4, (0,) * 8, (1,) + (0,) * 7 + (1,) + (0,) * 7,
                                    (0, 0, 0, 1, 1, 0, 1, 1) + (0,) * 10 + (1,) + (0,) * 13)), 5),
    "T5f (13 nodes)": (tree_target(((1, 1), (1, 1, 1, 1), (0, 1, 1, 0, 1, 0, 0, 1), (0,) * 9 + (1,) + (0,) * 5 + (1,), (0, 0),
                                    (0,) * 4, (1, 0, 0, 1, 0, 1, 1, 0), (0, 0, 0, 1, 1) + (0,) * 9 + (1, 0),
                                    (0,) * 18 + (1, 1) + (0,) * 10 + (1, 0))), 5),
})
LO, HI, N, NOISE = 0.2, 2.0, 200, 0.05


def recovered(key, D, f):
    """Exact up to an affine map: real-valued on a dense grid and a + b*fhat = f to 1e-8 relative."""
    g = np.linspace(LO, HI, 1000)
    fh = np.asarray(key_tree(key, D, g))
    if not np.all(np.isfinite(fh)) or np.abs(fh.imag).max() > 1e-8 or np.std(fh.real) == 0:
        return False
    A = np.stack([np.ones_like(g), fh.real], 1)
    r = f(g) - A @ np.linalg.lstsq(A, f(g), rcond=None)[0]
    return bool(np.abs(r).max() < 1e-8 * np.abs(f(g)).max())


def run(name, D, seed=0, **kw):
    f, _ = TARGETS[name]
    rng = np.random.default_rng(seed)
    x = rng.uniform(LO, HI, N)
    fx = f(x)
    y = 1.0 + 2.0 * (fx - fx.mean()) / fx.std() + rng.normal(0, NOISE, N)   # standardized signal
    t = time.time()
    params, losses = fit(jnp.asarray(x), jnp.asarray(y), D, seed=seed, **kw)
    top = posterior(params, x, y, D)
    k, w = top[0]
    best = int(np.nanargmin(losses[:, -200:].mean(1)))   # old selector: best final ELBO restart
    kb = snap(jax.tree.map(lambda p: p[best:best + 1, -1:], params), D).most_common(1)[0][0]
    return dict(target=name, D=D, seed=seed, secs=round(time.time() - t, 1), top_w=round(float(w), 3),
                recovered=recovered(k, D, f), any_in_top5=any(recovered(kk, D, f) for kk, _ in top[:5]),
                elbo_sel_recovered=recovered(kb, D, f), n_trees=len(top), expr=str(to_sympy(k, D)))


if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 3      # usage: python bench.py D [fit_kwarg=value ...]
    kw = {k: json.loads(v) for k, v in (a.split("=") for a in sys.argv[2:])}
    for name, (_, dmin) in TARGETS.items():
        if dmin <= D:
            for seed in range(3):
                print(json.dumps(run(name, D, seed, **kw)), flush=True)
