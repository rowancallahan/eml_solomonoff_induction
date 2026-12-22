"""Checks of core_poly.py: every expression below is scored as it should be; data are reproducible."""
import numpy as np, sympy as sp, core_poly as C
rng = np.random.default_rng(0); X = rng.uniform(.5, 3, (2000, 4)); xs = sp.symbols("x1:5", positive=True); S = lambda s: sp.sympify(s, locals={str(x): x for x in xs})
def exact(s, M, f):
    e, T = S(s), {frozenset(m.items()) for m in M}; m = C.expand(e, xs, X, f); return (m is not None and set(m) == T) or C.refit(e, xs, X, f, len(T))[0]
a, b, c, d = X.T; P = [{0: 1, 1: 1}]; f = 1 + 1.7 * a * b
assert exact("1.1 + 1.69*x1*x2", P, f) and exact("exp(.5 + 1.01*log(x1) + .98*log(x2)) + .9", P, f) and exact("x1*x2/0.6 + 1.02", P, f)
assert not exact("1.1 + 1.7*(x1+0.01)*(x2-0.02)", P, f) and not exact("1.7*x1*x2 + 0.01*x3", P, f) and not exact("1.7*x1*x2*(1+0.001*x1)", P, f) and not exact("1.7*x1*x2*x3**0.01", P, f) and not exact("1.7*x1", P, f)
M = [{0: 1}, {0: 2}, {1: 1}, {0: 1, 1: 1}]; f = 2 + a + .5 * a * a - b + .3 * a * b
assert exact("(x1 + 1.1)**2*0.49 + x2*(0.31*x1 - 1.02)", M, f) and not exact("x1 + x1**2 - x2", M, f)
M = [{0: 1, 1: 1, 2: -2}, {3: 1}]; f = a * b / c ** 2 + d
assert exact("x1*x2/x3**2*1.02 + 0.99*x4", M, f) and exact("(x1*x2*1.01 + x4*x3**2)/x3**2", M, f) and not exact("x1*x2/(x3**2 + 0.01) + x4", M, f) and exact("exp(log(x1)+log(x2)-2.03*log(x3)) + x4", M, f)
for s in (720000, 720040, 720107): A, B = C.data(s), C.data(s); assert (A["y"] == B["y"]).all() and np.allclose(A["ft"], A["a"] + sum(k * C.col(m, A["Xt"]) for k, m in zip(A["c"], A["M"])))
print("ok")
