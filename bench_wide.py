"""Classic symbolic-regression targets for wide_eml (multivariable, positive inputs), plus a gplearn baseline.
usage: python bench_wide.py METHOD [target ...] > results/wide_METHOD.jsonl
  METHOD in enum (beam enumeration + exact scoring), svi (relaxed-Bernoulli SVI proposals + exact scoring),
         enum_nomono (pure-EML library only, no weighted monomial units), gplearn;  or `libsizes`.
Recovery = the top formula, with its free constants refit to the noiseless target on 2000 fresh points in the
input box (rational coefficients stay fixed), matches the target to max relative error < 1e-8."""
import sys, json, time, numpy as np, sympy as sp
from scipy.optimize import least_squares
import wide_eml as W

U = lambda *r: r  # input box per variable
T = {  # name: (f(X), box, representable in wide_eml with Dlib (3 if p == 1 else 2), mono <= 3, width <= 4?)
    "x^2": (lambda X: X[:, 0] ** 2, [U(.5, 3)], True),
    "x^3": (lambda X: X[:, 0] ** 3, [U(.5, 3)], True),
    "sqrt(x)": (lambda X: np.sqrt(X[:, 0]), [U(.5, 3)], True),
    "Kepler 2 a^1.5": (lambda X: 2 * X[:, 0] ** 1.5, [U(.5, 3)], True),
    "Arrhenius 3 exp(-2/T)": (lambda X: 3 * np.exp(-2 / X[:, 0]), [U(1, 5)], True),
    "Gaussian exp(-x^2/2)": (lambda X: np.exp(-X[:, 0] ** 2 / 2), [U(.1, 3)], True),
    "sin(x)": (lambda X: np.sin(X[:, 0]), [U(.5, 3)], False),
    "x*y": (lambda X: X[:, 0] * X[:, 1], [U(.5, 3)] * 2, True),
    "x/y": (lambda X: X[:, 0] / X[:, 1], [U(.5, 3)] * 2, True),
    "KE m v^2/2": (lambda X: X[:, 0] * X[:, 1] ** 2 / 2, [U(.5, 3)] * 2, True),
    "I.6.2 normal(th; sig)": (lambda X: np.exp(-(X[:, 0] / X[:, 1]) ** 2 / 2) / np.sqrt(2 * np.pi) / X[:, 1],
                              [U(.1, 3), U(.5, 2)], True),
    "gravity G m1 m2/r^2": (lambda X: 6.674 * X[:, 0] * X[:, 1] / X[:, 2] ** 2, [U(1, 5), U(1, 5), U(1, 3)], True),
    "ideal gas P V/T": (lambda X: X[:, 0] * X[:, 1] / X[:, 2], [U(1, 5), U(1, 5), U(1, 3)], True),
    "KE+PE m v^2/2 + m g h": (lambda X: X[:, 0] * X[:, 1] ** 2 / 2 + 9.81 * X[:, 0] * X[:, 2], [U(.5, 3)] * 3, True),
    "I.10.7 m0/sqrt(1-v^2/c^2)": (lambda X: X[:, 0] / np.sqrt(1 - X[:, 1] ** 2 / X[:, 2] ** 2),
                                  [U(.5, 3), U(.1, .9), U(1, 2)], False),
    "I.12.2 Coulomb q1 q2/(4 pi eps r^2)": (lambda X: X[:, 0] * X[:, 1] / (4 * np.pi * X[:, 2] * X[:, 3] ** 2),
                                            [U(1, 5), U(1, 5), U(1, 5), U(1, 3)], True),
    "I.34.8 q v B/p": (lambda X: X[:, 0] * X[:, 1] * X[:, 2] / X[:, 3], [U(1, 5)] * 4, True),
    "I.13.12 G m1 m2 (1/r2 - 1/r1)": (lambda X: 6.674 * X[:, 0] * X[:, 1] * (1 / X[:, 3] - 1 / X[:, 2]),
                                      [U(1, 5), U(1, 5), U(3, 5), U(1, 2)], True),
}
N = 300

def data(name, noise, seed, n=N):
    f, box, _ = T[name]; rng = np.random.default_rng(seed); lo, hi = np.array(box).T
    X = rng.uniform(lo, hi, (n, len(box))); fx = f(X)
    y = fx * (1 + .01 * rng.standard_normal(n)) if noise == "rel" else fx + .05 * rng.standard_normal(n)
    Xg = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box)))
    return X, y, Xg, f(Xg)

def close(mu, fg, term=np.inf):  # exact match, and no superfluous free term (refit coefficient ~ 0)
    return bool(np.all(np.isfinite(mu)) and np.abs(mu - fg).max() < 1e-8 * np.abs(fg).max() and term > 1e-6)

def run_wide(name, noise, seed, method):
    X, y, Xg, fg = data(name, noise, seed); p = X.shape[1]; t = time.time()
    lib = W.library(X, 3 if p == 1 else 2, mono=0 if method == "enum_nomono" else min(3, p))
    post, ncand = W.posterior(X, y, lib, method="svi" if method == "svi" else "enum")  # enum_joint -> enum
    rec = [close(mu, fg, term) for mu, term in (W.refit(e, lib, Xg, fg) for e in post[:10])]
    return dict(target=name, noise=noise, seed=seed, method=method, secs=round(time.time() - t, 1), K=len(lib["trees"]),
                n_candidates=ncand, n_scored=len(post), top_score=round(post[0]["score"], 2), recovered=rec[0],
                in_top3=any(rec[:3]), rec_mass_top10=round(sum(e["mass"] for e, r in zip(post, rec) if r), 3),
                top_fmass=round(post[0]["fmass"], 3), rec_fmass=round(max([e["fmass"] for e, r in zip(post, rec) if r], default=0), 3),
                top3=[(round(e["mass"], 3), round(e["fmass"], 3), e["link"], str(W.to_sympy(e, lib, p))) for e in post[:3]])

def run_gplearn(name, noise, seed):
    from gplearn.genetic import SymbolicRegressor
    X, y, Xg, fg = data(name, noise, seed); t = time.time()
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log"), random_state=seed, n_jobs=1).fit(X, y)
    xs = sp.symbols(f"X0:{X.shape[1]}", positive=True)
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: sp.Integer(1) if b == 0 else a / b,
               sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.Integer(0) if a == 0 else sp.log(sp.Abs(a)), **{str(s): s for s in xs})
    expr = sp.sympify(eval(str(m._program), {"__builtins__": {}}, ops))  # sympy auto-simplifies; sp.simplify crashed on zoo
    consts = sorted(expr.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(consts) + 1}")
    tmpl = expr.subs(dict(zip(consts, cs))); g = sp.lambdify([cs, xs], tmpl, "numpy")
    with np.errstate(all="ignore"):  # refit the constants to the noiseless target (same criterion as wide_eml)
        res = lambda k: np.broadcast_to(g(list(k) + [0], list(Xg.T)), fg.shape) - fg
        k0 = [float(c) for c in consts]; ok = bool(consts) and np.all(np.isfinite(res(k0)))
        mu = res(least_squares(res, k0, method="lm").x if ok else k0) + fg  # non-finite start -> not recovered
    return dict(target=name, noise=noise, seed=seed, method="gplearn", secs=round(time.time() - t, 1),
                recovered=close(mu, fg), expr=str(expr), length=int(m._program.length_))

if __name__ == "__main__":
    method, names = sys.argv[1], sys.argv[2:] or list(T)
    if method == "enum_joint": W.JOINT_EVIDENCE = True  # joint-covariance evidence (scoring-bug fix, notes/pde_ode.md)
    if method == "libsizes":
        for p in (1, 2, 3, 4):
            for D in (1, 2, 3):
                X = np.random.default_rng(0).uniform(.5, 3, (40 if D == 3 and p > 2 else N, p)); t = time.time()
                print(json.dumps(dict(p=p, D=D, pure=len(W.library(X, D, 0)["trees"]),
                                      with_mono=len(W.library(X, D, min(3, p))["trees"]), secs=round(time.time() - t))), flush=True)
        sys.exit()
    for name in names:
        for noise in ("rel", "abs"):
            for seed in range(3):
                r = run_gplearn(name, noise, seed) if method == "gplearn" else run_wide(name, noise, seed, method)
                print(json.dumps(r), flush=True)
