"""Benchmark for complex_eml.py vs the real-only wide_eml library, pysindy (poly + Fourier) and gplearn (with sin/cos).
usage: python bench_complex.py METHOD [target ...] > results/complex_METHOD.jsonl   METHOD in complex, real, sindy, gplearn
Noise: additive N(0, (level * sd f)^2), level in {1%, 5%}; 3 seeds; N = 200.
Exact = selected structure, free constants refit to the noiseless target on 2000 fresh points, max rel error < 1e-6
(and no term refits to ~0). fit_err = rel RMS of the noisy-data fit vs the noiseless target on the fresh points."""
import sys, json, time, numpy as np, sympy as sp
from scipy.optimize import least_squares
import complex_eml as C

T = {  # name: (f, box)
    "sin x": (lambda X: np.sin(X[:, 0]), [(0, 6)]),
    "cos x": (lambda X: np.cos(X[:, 0]), [(0, 6)]),
    "2.5cos(1.5t+0.7)": (lambda X: 2.5 * np.cos(1.5 * X[:, 0] + .7), [(0, 10)]),
    "damped e^-0.3t cos(2t+0.5)": (lambda X: np.exp(-.3 * X[:, 0]) * np.cos(2 * X[:, 0] + .5), [(0, 10)]),
    "sqrt(x^2+y^2)": (lambda X: np.hypot(X[:, 0], X[:, 1]), [(.5, 3), (-2, 2)]),
    "x^2+y^2": (lambda X: X[:, 0] ** 2 + X[:, 1] ** 2, [(.5, 3), (-2, 2)]),
    "atan2(y,x)": (lambda X: np.arctan2(X[:, 1], X[:, 0]), [(.5, 3), (-2, 2)]),
    "Gaussian e^-x^2/2": (lambda X: np.exp(-X[:, 0] ** 2 / 2), [(-3, 3)]),
    "relativistic 1/sqrt(1-v^2)": (lambda X: 1 / np.sqrt(1 - X[:, 0] ** 2), [(0, .95)]),
    "Snell sin t1/sin t2": (lambda X: np.sin(X[:, 0]) / np.sin(X[:, 1]), [(.2, 1.4)] * 2),
    "pendulum 2pi sqrt(L/g)": (lambda X: 2 * np.pi * np.sqrt(X[:, 0] / X[:, 1]), [(.5, 3), (5, 15)]),
    "projectile v^2 sin(2t)/g": (lambda X: X[:, 0] ** 2 * np.sin(2 * X[:, 1]) / X[:, 2], [(1, 5), (.1, 1.4), (5, 15)]),
    "Michaelis-Menten 2x/(0.5+x)": (lambda X: 2 * X[:, 0] / (.5 + X[:, 0]), [(.05, 4)]),
    "Hill 2x^2/(2.25+x^2)": (lambda X: 2 * X[:, 0] ** 2 / (2.25 + X[:, 0] ** 2), [(.2, 4)]),
    "x^2": (lambda X: X[:, 0] ** 2, [(.5, 3)]),
    "gravity 6.674 m1 m2/r^2": (lambda X: 6.674 * X[:, 0] * X[:, 1] / X[:, 2] ** 2, [(1, 5), (1, 5), (1, 3)]),
}
N = 200

def data(name, level, seed):
    f, box = T[name]; rng = np.random.default_rng(seed); lo, hi = np.array(box, float).T
    X = rng.uniform(lo, hi, (N, len(box))); fx = f(X); y = fx + level * fx.std() * rng.standard_normal(N)
    Xg = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box)))
    return X, y, Xg, f(Xg)

relrms = lambda mu, fg: float(np.sqrt(np.mean((mu - fg) ** 2)) / fg.std())

def run_complex(X, y, Xg, fg):
    lib, post = C.posterior(X, y); m = post[0]; ok, err = C.refit_check(m, lib, Xg, fg)
    return dict(K=len(lib), exact=ok, refit_err=err, fit_err=relrms(m["predict"](Xg), fg), mass=round(m["fmass"], 3),
                depth=max(lib[k]["depth"] for k in m["S"]), formula=C.describe(m, lib),
                top3=[(round(q["fmass"], 3), C.describe(q, lib)) for q in post[1:3]])

def run_real(X, y, Xg, fg):
    import wide_eml as W
    p = X.shape[1]; lib = W.library(X, 3 if p == 1 else 2, mono=min(3, p)); post, _ = W.posterior(X, y, lib); e = post[0]
    mu, term = W.refit(e, lib, Xg, fg)
    F = lambda Z: np.stack([W.ev(lib["trees"][k], Z).real for k in e["S"]], 1)
    Fd, Fg = F(X), F(Xg); mud, b, _ = W.fit_free(Fd, y, e["link"], e["fixed"])  # noisy-data fit, applied at fresh points
    free = iter(b); c = np.array([float(e["fixed"][i]) if i in e["fixed"] else next(free) for i in range(Fd.shape[1])])
    fit = np.mean(mud - Fd @ c) + Fg @ c if e["link"] == "id" else np.exp(np.mean(np.log(mud) - Fd @ c) + Fg @ c)
    return dict(K=len(lib["trees"]), exact=bool(np.isfinite(mu).all() and np.abs(mu - fg).max() < 1e-6 * np.abs(fg).max() and term > 1e-6),
                refit_err=float(np.abs(mu - fg).max() / np.abs(fg).max()), fit_err=relrms(fit, fg), mass=round(e["fmass"], 3),
                formula=str(W.to_sympy(e, lib, p)))

def run_sindy(X, y, Xg, fg):
    import pysindy as ps
    lib = ps.PolynomialLibrary(degree=3) + ps.FourierLibrary(n_frequencies=2); lib.fit(X)
    Th, Thg = np.asarray(lib.transform(X)), np.asarray(lib.transform(Xg)); best = None
    for tr in (["id", "log"] if (y > 0).all() else ["id"]):
        t = y if tr == "id" else np.log(y); inv = (lambda z: z) if tr == "id" else np.exp
        for thr in np.logspace(-3, 2, 21):
            o = ps.STLSQ(threshold=thr, normalize_columns=True).fit(Th, t); sup = np.flatnonzero(o.coef_[0])
            if not len(sup): continue
            c = np.linalg.lstsq(Th[:, sup], t, rcond=None)[0]; rss = np.sum((inv(Th[:, sup] @ c) - y) ** 2)
            bic = N * np.log(rss / N) + len(sup) * np.log(N)
            if best is None or bic < best[0]: best = (bic, tr, sup, c, inv)
    _, tr, sup, c, inv = best; tg = fg if tr == "id" else np.log(np.abs(fg) + 1e-300)
    cg = np.linalg.lstsq(Thg[:, sup], tg, rcond=None)[0]; mu = inv(Thg[:, sup] @ cg)
    names = lib.get_feature_names()
    small = np.min(np.abs(cg) * Thg[:, sup].std(0) + (Thg[:, sup].std(0) == 0)) < 1e-6 * tg.std()  # superfluous term
    return dict(exact=bool(np.abs(mu - fg).max() < 1e-6 * np.abs(fg).max() and not small),
                refit_err=float(np.abs(mu - fg).max() / np.abs(fg).max()), fit_err=relrms(inv(Thg[:, sup] @ c), fg),
                formula=f"{tr}: " + " + ".join(f"{ci:.4g}*{names[j]}" for ci, j in zip(c, sup)))

def run_gplearn(X, y, Xg, fg, seed):
    from gplearn.genetic import SymbolicRegressor
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos"), random_state=seed, n_jobs=1).fit(X, y)
    xs = sp.symbols(f"X0:{X.shape[1]}", real=True)
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: sp.Integer(1) if b == 0 else a / b,
               sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.Integer(0) if a == 0 else sp.log(sp.Abs(a)),
               sin=sp.sin, cos=sp.cos, **{str(s): s for s in xs})
    expr = sp.sympify(eval(str(m._program), {"__builtins__": {}}, ops))
    consts = sorted(expr.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(consts) + 1}")
    g = sp.lambdify([cs, xs], expr.subs(dict(zip(consts, cs))), "numpy")
    with np.errstate(all="ignore"):
        res = lambda k: np.broadcast_to(g(list(k) + [0], list(Xg.T)), fg.shape).astype(float) - fg
        k0 = [float(c) for c in consts]; fit = res(k0) + fg; ok = bool(consts) and np.all(np.isfinite(res(k0)))
        mu = res(least_squares(res, k0, method="lm").x if ok else k0) + fg
    return dict(exact=bool(np.isfinite(mu).all() and np.abs(mu - fg).max() < 1e-6 * np.abs(fg).max()),
                refit_err=float(np.abs(mu - fg).max() / np.abs(fg).max()), fit_err=relrms(fit, fg) if np.isfinite(fit).all() else None,
                formula=str(expr), length=int(m._program.length_))

def table():  # markdown summary of results/complex_*.jsonl: exact/6, median fit_err, median secs
    R = {m: [json.loads(l) for l in open(f"results/complex_{m}.jsonl")] for m in ("real", "complex", "sindy", "gplearn")}
    assert all(len({(r["target"], r["noise"], r["seed"]) for r in v}) == len(v) for v in R.values())  # no duplicate runs
    print("| target | " + " | ".join(f"{m} exact (1%/5%) · fit err · s" for m in R) + " |\n" + "|---" * (len(R) + 1) + "|")
    tot = {m: 0 for m in R}
    for name in T:
        row = []
        for m, rs in R.items():
            r = [x for x in rs if x["target"] == name]
            if not r: row.append("–"); continue
            e = [sum(x["exact"] for x in r if x["noise"] == lv) for lv in (.01, .05)]; tot[m] += sum(e)
            fe = np.median([x["fit_err"] if x.get("fit_err") is not None else np.inf for x in r])
            row.append(f"{e[0]}/{e[1]} · {fe:.2g} · {np.median([x['secs'] for x in r]):.0f}")
        print(f"| {name} | " + " | ".join(row) + " |")
    print("| **total exact** | " + " | ".join(f"**{tot[m]}/{len([x for x in R[m]])}**" for m in R) + " |")

if __name__ == "__main__":
    if sys.argv[1] == "table": table(); sys.exit()
    method, names = sys.argv[1], sys.argv[2:] or list(T)
    for name in names:
        for level in (.01, .05):
            for seed in range(3):
                X, y, Xg, fg = data(name, level, seed); t = time.time()
                r = dict(complex=run_complex, real=run_real, sindy=run_sindy)[method](X, y, Xg, fg) if method != "gplearn" \
                    else run_gplearn(X, y, Xg, fg, seed)
                print(json.dumps(dict(target=name, noise=level, seed=seed, method=method, secs=round(time.time() - t, 1), **r)), flush=True)
