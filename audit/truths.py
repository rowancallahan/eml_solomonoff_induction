"""Symbolic truth of every grid row, obtained by calling the suite's own truth function on symbols (so nothing is retyped), and the node count used for the "nearly right" grade.
usage: cd grid-linear checkout; python truths.py   checks every distinct truth against the suite's held-out values"""
import os, sys; sys.path[:0] = [os.getcwd()]
import numpy as np, sympy as sp, functools, inspect
import grid_mae as GM, bench_rand as BR, bench_classic as BC, new_forms as NF
class W:  # numpy calls x.exp() etc. on object arrays
    __array_priority__ = 1000
    def __init__(s, e): s.e = sp.sympify(e)
u = lambda a: a.e if isinstance(a, W) else sp.nsimplify(a) if isinstance(a, (int, np.integer)) else sp.Float(float(a))
for n, f in dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, truediv=lambda a, b: a / b, pow=lambda a, b: a ** (sp.nsimplify(b) if b.is_Float else b)).items():
    setattr(W, f"__{n}__", lambda s, o, f=f: W(f(s.e, u(o))) if not isinstance(o, np.ndarray) else NotImplemented); setattr(W, f"__r{n}__", lambda s, o, f=f: W(f(u(o), s.e)))
W.__neg__ = lambda s: W(-s.e)
for n, g in dict(exp=sp.exp, log=sp.log, sqrt=sp.sqrt, sin=sp.sin, cos=sp.cos, tan=sp.tan, tanh=sp.tanh, arcsin=sp.asin, arccos=sp.acos, arctan=sp.atan, sinh=sp.sinh, cosh=sp.cosh, log10=lambda a: sp.log(a) / sp.log(10), log2=lambda a: sp.log(a) / sp.log(2), expm1=lambda a: sp.exp(a) - 1, log1p=lambda a: sp.log(1 + a)).items(): setattr(W, n, lambda s, g=g: W(g(s.e)))
def draws(c, k):  # f0, b0 and the scale of a random draw
    src = inspect.getsource(BR.draw); a = "return dict(X=X,"; assert src.count(a) == 1; ns = dict(vars(BR)); exec(src.replace(a, "return dict(f0=f0, b0=b0, scale=a if FIT[nf] == 'poisson' else 1., X=X,"), ns); D = ns["draw"](k, "law" if c == "rand_classic" else None); return lambda X: D["scale"] * (D["f0"](X) + D["b0"])
@functools.lru_cache(maxsize=None)
def truth_key(s, c, k):  # distinct truths only
    return (s, c, k) if s in ("random", "linreg") else (s, c if s in ("odd", "autofe", "nguyen") or s.startswith("srbench") else c.split("|")[0], 0)
def fun(s, c, k):
    c = c.split("|")[0]
    if s == "random": return draws(c, k)
    if s == "classic": return lambda X: BC.T[c][1](*X.T)
    if s == "new_forms": return lambda X: NF.NEW[c][0](*X.T)
    if s == "fair_term": lo, hi = np.array(BC.T[c][2], float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(lo))); b = BC.T[c][1](*Z.T).std() / Z[:, 0].std(); return lambda X: BC.T[c][1](*X.T) + b * X[:, 0]
    if s == "wide": import bench_wide as BW; return BW.T[c][0]
    if s == "autofe": import bench_autofe as BA; return BA.TR[c][0]
    if s == "odd": import bench_odd as BO; return BO.TRUTHS[c][0]
    if s == "poisson": import bench_poisson as BP; t = BP.T[c]; return lambda X: t[2](X, t[3])
    if s == "linreg": import bench_linreg as BL; b, g = BL.sim(seed=k, **BL.REGIMES[c])[4:]; J = np.flatnonzero(b); return lambda X: 1 + sum(b[j] * X[:, j] for j in J) + (g[2] * X[:, g[0]] * X[:, g[1]] if g else 0)
    import data_papers as D; assert s == "nguyen"; t = D.gen(c)[2]; return lambda X: eval(t, {q: getattr(np, q) for q in ("sin", "cos", "log", "sqrt")} | {f"x{j}": z for j, z in enumerate(X.T)})
@functools.lru_cache(maxsize=None)
def _sym(s, c, k, p):  # -> sympy truth in x1..xp
    if s.startswith("srbench"): import srbench as S; *_, t, cols = S.load(c, 0, 0); return t.xreplace(dict(zip(cols, sp.symbols(f"x1:{p + 1}", real=True))))
    X = np.empty((1, p), object); X[0] = [W(v) for v in sp.symbols(f"x1:{p + 1}", real=True)]; return np.ravel(fun(s, c, k)(X))[0].e
def sym(s, c, k, p): return _sym(*truth_key(s, c, k), p)
def nodes(e):  # binary expression tree, the same count for truth and model.  a - b and -a: the minus is free; 1/a, sqrt(a), a^n: one node each (a^-n: two); a^b in general: one node plus b
    if not e.args: return 1
    if e.is_Mul and e.args[0] == -1: return nodes(sp.Mul(*e.args[1:]))
    if e.is_Add or e.is_Mul: return sum(map(nodes, e.args)) + len(e.args) - 1
    if e.is_Pow and e.exp.is_number and abs(float(e.exp)) in (.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10): v = float(e.exp); return nodes(e.base) + 1 + (v < 0 and v != -1)
    return 1 + sum(map(nodes, e.args))
def test():
    x, y = sp.symbols("x y"); assert [nodes(q) for q in (x + y, x - y, x / y, 2.5 * x, x ** 2, x ** -2, sp.sqrt(x), sp.exp(-x), x ** 1.7, 2 * x + 3, x * y / 2)] == [3, 3, 4, 3, 2, 3, 2, 2, 3, 5, 5]
if __name__ == "__main__":
    test(); import audit_cells as A; seen = {}
    for m, s, c, k, *_ in A.rows(): seen.setdefault(truth_key(s, c, k), (s, c, k))
    for s, c, k in seen.values():
        X, y, pts = GM.data(s, c.split("|")[0] if s == "random" else c, k); e = sym(s, c, k, X.shape[1]); g = sp.lambdify(sp.symbols(f"x1:{X.shape[1] + 1}", real=True), e, "numpy")
        for Z, f in pts: d = np.abs(g(*Z.T) - f).max() / np.abs(f).max(); assert d < 1e-9, (s, c, k, d, e)
    print("truths checked", len(seen))
