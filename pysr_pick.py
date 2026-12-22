"""Second PySR column: pick from the stored front by N log(mse) + complexity log(N), PySR's own complexity, nothing tuned. Fixed before any grid front was seen.
pick(X, y, front, poisson=False) -> index.  front: list of dict(equation or expr, loss, complexity); poisson: the equation is log(mean), mse is taken on the scale of y."""
import numpy as np, sympy as sp
def pick(X, y, front, poisson=False):
    X, y = np.asarray(X, float), np.asarray(y, float); N = len(y); assert front and len(X) == N; xs = sp.symbols(f"x1:{X.shape[1] + 1}"); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2); S = []
    for m in front:
        e = sp.sympify(m["equation"] if "equation" in m else m["expr"], locals=loc); f = np.asarray(sp.lambdify(xs, e, "numpy")(*X.T), float); mse = float(np.mean((y - (np.exp(f) if poisson else f)) ** 2))
        assert poisson or abs(mse - m["loss"]) < 1e-2 * m["loss"] + 1e-9 * y.var(), ("equation does not reproduce its stored loss: wrong data or rounded equation", mse, m["loss"]); S.append(N * np.log(max(mse, 1e-300)) + m["complexity"] * np.log(N))
    return int(np.nanargmin(S))
def test():
    rng = np.random.default_rng(0); X = rng.uniform(1, 3, (200, 2)); y = 2 * X[:, 0] + rng.normal(0, .5, 200); F = [("x1", 1), ("2.0*x1", 3), ("2.0*x1 + 0.001*sin(x2)", 8)]
    fr = [dict(equation=q, complexity=c, loss=float(np.mean((y - f) ** 2))) for (q, c), f in zip(F, (X[:, 0], 2 * X[:, 0], 2 * X[:, 0] + .001 * np.sin(X[:, 1])))]; assert pick(X, y, fr) == 1
    c = rng.poisson(np.exp(X[:, 0])).astype(float); assert pick(X, c, [dict(equation=q, complexity=k, loss=0) for q, k in (("1.5", 1), ("x1", 1), ("x1 + 0.0001*x2", 5))], True) == 1; print("ok")
if __name__ == "__main__": test()
