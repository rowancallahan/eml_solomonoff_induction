"""Benchmark: y = a + b f(x) + noise for f with known EML trees; does the top snapped tree recover f?"""
import sys, time, json
import numpy as np, jax.numpy as jnp
from eml_svi import fit, snap, to_sympy, key_tree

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
}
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
    guide, params, losses, final = fit(jnp.asarray(x), jnp.asarray(y), D, seed=seed, **kw)
    top = snap(guide, params, D)
    k, c = top[0]
    return dict(target=name, D=D, seed=seed, secs=round(time.time() - t, 1), top_frac=c / sum(n for _, n in top),
                recovered=recovered(k, D, f), any_in_top5=any(recovered(kk, D, f) for kk, _ in top[:5]),
                expr=str(to_sympy(k, D)), elbo=float(final.min()))


if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for name, (_, dmin) in TARGETS.items():
        if dmin <= D:
            for seed in range(3):
                print(json.dumps(run(name, D, seed)), flush=True)
