"""Second PySR column: pick from the stored front by N log(mse) + complexity log(N), PySR's own complexity, nothing tuned. Fixed before any grid front was seen.
mse is recomputed in double precision: PySR's stored loss is Float32, and long members such as sin(4.5e10 / x^2) fit its rounding. The check that a front belongs to the data accepts either precision and asks only the five simplest members: sin(exp(x + 17)) in Float32 differs between libraries.
pick(X, y, front, poisson=False) -> index.  front: list of dict(equation or expr, loss, complexity); poisson: the equation is already the mean, exp(...), and loss is half the Poisson deviance; the rule still uses the mse."""
import numpy as np, sympy as sp
from scipy.special import xlogy
def loss32(X, y, m, poisson):  # PySR's own loss, evaluated as PySR does: Float32, in the written order
    np.seterr(all="ignore"); F = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos", "square")}; f = np.asarray(eval(m["equation"] if "equation" in m else m["expr"], {"__builtins__": {}}, F | {f"x{j + 1}": X[:, j].astype(np.float32) for j in range(X.shape[1])}), float)
    return float(np.mean(f - y * np.log(f) + xlogy(y, y) - y if poisson else (f - y) ** 2))
def pick(X, y, front, poisson=False):
    X, y = np.asarray(X, float), np.asarray(y, float); N = len(y); assert front and len(X) == N; xs = sp.symbols(f"x1:{X.shape[1] + 1}"); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2); S = []; good = []
    for m in front:
        e = sp.sympify(m["equation"] if "equation" in m else m["expr"], locals=loc); f = np.asarray(sp.lambdify(xs, e, "numpy")(*X.T), float); mse = float(np.mean((y - f) ** 2))
        near = lambda v, tol: abs(v - m["loss"]) < tol * m["loss"] + 1e-9 * y.var()
        good.append(not poisson and near(mse, 1e-2) or near(loss32(X, y, m, poisson), 3e-2)); S.append(N * np.log(max(mse, 1e-300)) + m["complexity"] * np.log(N))
    simple = np.argsort([m["complexity"] for m in front], kind="stable")[:5]; assert all(good[i] for i in simple), ("the front does not reproduce its stored losses: wrong data", good); return int(np.nanargmin(S))
def test():
    rng = np.random.default_rng(0); X = rng.uniform(1, 3, (200, 2)); y = 2 * X[:, 0] + rng.normal(0, .5, 200); F = [("x1", 1), ("2.0*x1", 3), ("2.0*x1 + 0.001*sin(x2)", 8)]
    fr = [dict(equation=q, complexity=c, loss=float(np.mean((y - f) ** 2))) for (q, c), f in zip(F, (X[:, 0], 2 * X[:, 0], 2 * X[:, 0] + .001 * np.sin(X[:, 1])))]; assert pick(X, y, fr) == 1
    c = rng.poisson(np.exp(X[:, 0])).astype(float); Q = (("exp(1.5)", 1), ("exp(x1)", 1), ("exp(x1 + 0.0001*x2)", 5)); assert pick(X, c, [dict(m, loss=loss32(X, c, m, True)) for q, k in Q for m in [dict(equation=q, complexity=k)]], True) == 1; print("ok")
if __name__ == "__main__": test()
