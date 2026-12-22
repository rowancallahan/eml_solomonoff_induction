"""Suites outside the headline path (moved from bench_unified.py): wide, autofe, single, ode, and the sympy export of a MAP (field `equation`).
usage: python bench_suites.py SUITE [names...] > results/fast_SUITE.jsonl  (SHARD=k/n)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, itertools, numpy as np, sympy as sp
import graph_eml as G
from bench_unified import shard, row
eq = lambda g, out: dict(equation=equation(g["st"], g["m"].p))  # post hook: add the sympy equation to a row

def sym(e, xs, th):  # tree -> sympy
    if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
    if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(next(th), 6); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
    a = [sym(c, xs, th) for c in e[1:]]
    return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul,
                sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
def equation(st, p):
    xs = sp.symbols(f"x1:{p + 1}", positive=True); K = len(st.trees); it = iter(st.v[1 + K:]); c = [sp.Rational(dict(st.fix)[i]) if i in dict(st.fix) else sp.Float(b, 6) for i, b in enumerate(st.v[:1 + K])]; eta = c[0] + sum(b * sym(e, xs, it) for b, e in zip(c[1:], st.trees))
    return str(sp.exp(eta) if st.top else eta)

def wide(names=None, seeds=(0, 1, 2), noises=("rel", "abs")):
    import bench_wide as BW
    for name, nz, seed in shard(itertools.product(names or list(BW.T), noises, seeds)):
        X, y, Xg, fg = BW.data(name, nz, seed); row("wide", X, y, "lognormal" if nz == "rel" and y.min() > 0 else "normal", Xg, fg, 1e-8, dict(target=name, nz=nz, seed=seed, p=X.shape[1]), seed=seed, post=eq)

def autofe(truths=("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "gravity", "single-exp"), seeds=(0, 1, 2)):
    import bench_autofe as BA
    for truth, seed in shard(itertools.product(truths, seeds)):
        X, y, Xt, ft, yt, fam, true = BA.sim(truth, 5, 1000, 10, seed); row("autofe", X, y, "lognormal" if fam == "lognormal" else "normal", Xt, ft, 1e-6, dict(target=truth, seed=seed, p=5, true=list(true["keys"])), seed=seed, post=eq)

def single(names=None, seeds=(0,)):
    import bench as B
    for name, seed in shard(itertools.product(names or [k for k in B.TARGETS if isinstance(k, str)], seeds)):
        f, D = B.TARGETS[name]; rng = np.random.default_rng(seed); xv = rng.uniform(B.LO, B.HI, B.N); fx = f(xv); y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N)
        Xg = np.linspace(B.LO, B.HI, 1000)[:, None]; row("single", xv[:, None], y, "normal", Xg, f(Xg[:, 0]), 1e-6, dict(target=name, depth=D, seed=seed, p=1), seed=seed, post=eq)

ODES = {  # name: (state names, rhs strings, z0, test z0, T); same systems / derivative estimator as pde_ode.py (SG w=31 cubic, stride 10, 1% noise)
    "exp decay": (["x"], ["-0.7*x"], [2.], [8.], 5), "logistic": (["x"], ["1.3*x - 0.13*x**2"], [.5], [15.], 8),
    "damped oscillator": (["x", "v"], ["v", "-4*x - 0.3*v"], [2., 0.], [-1., 3.], 10),
    "Lotka-Volterra": (["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [.5, 1.5], 15), "pendulum": (["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8)}
def ode(names=None, noise=.01):
    from scipy.integrate import solve_ivp
    from scipy.signal import savgol_filter as sg
    for name in shard(names or list(ODES)):
        sn, rhs, z0, z1, T = ODES[name]; syms = sp.symbols(sn, real=True); F = sp.lambdify(syms, [sp.sympify(r, locals=dict(zip(sn, syms))) for r in rhs]); t = np.linspace(0, T, 1000)
        sim = lambda z: solve_ivp(lambda _, z: F(*z), t[[0, -1]], z, t_eval=t, rtol=1e-9, atol=1e-9).y.T
        Z = sim(z0); Zn = Z + noise * Z.std(0) * np.random.default_rng(0).standard_normal(Z.shape)
        Zs, dZ = sg(Zn, 31, 3, axis=0)[15:-15:10], sg(Zn, 31, 3, deriv=1, delta=t[1], axis=0)[15:-15:10]; Xg = np.r_[Z, sim(z1)][::5]; fgs = np.array([F(*z) for z in Xg], float)
        for i, v in enumerate(sn): row("ode", Zs, dZ[:, i], "normal", Xg, fgs[:, i], 1e-6, dict(target=f"{name}: d{v}/dt = {rhs[i]}", system=name, seed=0, p=len(sn)), eq)

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
