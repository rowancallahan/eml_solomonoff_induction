"""Extrapolation suite with odd terms. sim(truth, seed) -> dict(X, y, Xi, fi, Xe, fe, Xg, fg, lib)
p = 10 inputs ~ U(.5, 3), N = 1000, y = f + 5% rms(f) noise; train = lower 70% of every input range (X, Xg), Xi in-distribution test, Xe = upper 30%.
Xg, fg: 2000 noiseless train-box points (structure check). lib: true terms in the {x_j, x_i x_j} library (None if not expressible there)."""
import numpy as np
LO, HI, P, N = .5, 3., 10, 1000
def lin(X, c): return 1 + sum(v * X[:, j] for j, v in c.items())       # intercept 1 + sparse linear part
C3 = {3: 1.2, 4: -0.8, 5: 1.6}                                        # linear part on x4, x5, x6 (x1..x3 are in the odd term)
TRUTHS = {  # name: (f(X) with 0-based columns, true library terms)
    "lin+1.5x1x2":     (lambda X: lin(X, C3) + 1.5 * X[:, 0] * X[:, 1], {"x4", "x5", "x6", "x1*x2"}),
    "lin+x1x2x3":      (lambda X: lin(X, C3) + X[:, 0] * X[:, 1] * X[:, 2], None),
    "x1/x2+x3":        (lambda X: X[:, 0] / X[:, 1] + X[:, 2], None),
    "exp(.5x1)+x2x3":  (lambda X: np.exp(.5 * X[:, 0]) + X[:, 1] * X[:, 2], None),
    "ln(x1)*x2":       (lambda X: np.log(X[:, 0]) * X[:, 1], None),
    "x1^2*x2-x3":      (lambda X: X[:, 0] ** 2 * X[:, 1] - X[:, 2], None),
    "x1x2/x3^2":       (lambda X: X[:, 0] * X[:, 1] / X[:, 2] ** 2, None),
    "3lin+2inter":     (lambda X: lin(X, {0: 1.5, 1: -1., 2: .8}) + 1.5 * X[:, 3] * X[:, 4] - 1.2 * X[:, 5] * X[:, 6], {"x1", "x2", "x3", "x4*x5", "x6*x7"}),
}
def sim(truth, seed):
    f, lib = TRUTHS[truth]; rng = np.random.default_rng([seed, list(TRUTHS).index(truth)]); cut = LO + .7 * (HI - LO)
    X, Xg, Xi = (rng.uniform(LO, cut, (n, P)) for n in (N, 2000, 2000)); Xe = rng.uniform(cut, HI, (2000, P)); fx = f(X)
    return dict(X=X, y=fx + .05 * np.sqrt(np.mean(fx ** 2)) * rng.standard_normal(N), Xi=Xi, fi=f(Xi), Xe=Xe, fe=f(Xe), Xg=Xg, fg=f(Xg), lib=lib)
