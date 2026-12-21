"""Auto-feature-engineering simulations (linear + one engineered term, p inputs, only some matter), used by bench_unified.py autofe.
sim(truth, p, N, snr, seed) -> X, y, Xt, ft, yt, family, dict(keys=true feature names). x ~ U(.5, 2.5); additive noise sd = sd(f)/snr
(gravity / single-exp: multiplicative lognormal noise, sd 1/snr)."""
import numpy as np
LIN = lambda X: 1 + 2 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2]
TR = {"linear": (LIN, ["x1", "x2", "x3"]), "lin+x1x2": (lambda X: LIN(X) + 1.5 * X[:, 0] * X[:, 1], ["x1", "x2", "x3", "x1*x2"]),
      "lin+x3/x4": (lambda X: LIN(X) + 2 * X[:, 2] / X[:, 3], ["x1", "x2", "x3", "x3/x4"]), "lin+exp": (lambda X: LIN(X) + 2 * np.exp(-X[:, 1]), ["x1", "x2", "x3", "exp(-x2)"]),
      "lin+ln": (lambda X: LIN(X) + 2 * np.log(X[:, 2]), ["x1", "x2", "x3", "ln(x3)"]), "gravity": (lambda X: 6.674 * X[:, 0] * X[:, 1] / X[:, 2] ** 2, ["x1*x2/x3^2"]),
      "single-exp": (lambda X: 3 * np.exp(-X[:, 0]), ["exp(-x1)"])}
def sim(truth, p, N, snr, seed):
    f, keys = TR[truth]; rng = np.random.default_rng(seed); X, Xt = rng.uniform(.5, 2.5, (N, p)), rng.uniform(.5, 2.5, (2000, p)); fam = "lognormal" if truth in ("gravity", "single-exp") else "gaussian"
    noise = lambda fx: fx * np.exp(rng.standard_normal(len(fx)) / snr) if fam == "lognormal" else fx + np.std(fx) / snr * rng.standard_normal(len(fx))
    ft = f(Xt); return X, noise(f(X)), Xt, ft, noise(ft), fam, dict(keys=keys)
