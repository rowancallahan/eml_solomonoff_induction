"""Classic physics + biology/kinetics benchmark: wide EML (pure library), macro grammar, SINDy / SINDy-PI, gplearn.
usage: python bench_classic.py METHOD [target ...] > results/classic_METHOD.jsonl   (METHOD: wide, macro, sindy, sindy_pi, gplearn)
       python bench_classic.py plot
Data: N = 300 uniform in the box; y = f + N(0, (lvl * rms f)^2), lvl in {1%, 5%}; seeds 0-2.
Recovered = top formula, free constants refit to the noiseless f on 2000 fresh points (snapped rationals fixed),
has max |error| < 1e-6 max |f| and no refit term ~ 0."""
import sys, os, json, time, contextlib, io, numpy as np, sympy as sp
from scipy.optimize import least_squares
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
I = lambda lo, hi: (lo, hi)
G, PI = 6.674, np.pi
T = {  # name: (group, f(X columns), box)
    "gravity G m1 m2/r^2": ("phys", lambda m1, m2, r: G * m1 * m2 / r ** 2, [I(1, 5), I(1, 5), I(1, 3)]),
    "Coulomb q1 q2/(4 pi eps r^2)": ("phys", lambda q1, q2, e, r: q1 * q2 / (4 * PI * e * r ** 2), [I(1, 5)] * 3 + [I(1, 3)]),
    "kinetic m v^2/2": ("phys", lambda m, v: m * v ** 2 / 2, [I(.5, 3)] * 2),
    "potential m g h": ("phys", lambda m, h: 9.81 * m * h, [I(.5, 3)] * 2),
    "grav. potential G M m/r": ("phys", lambda M_, m, r: G * M_ * m / r, [I(1, 5), I(1, 5), I(1, 3)]),
    "Kepler T = 2pi sqrt(a^3/(G M))": ("phys", lambda a, M_: 2 * PI * np.sqrt(a ** 3 / (G * M_)), [I(1, 5), I(1, 5)]),
    "pendulum 2pi sqrt(L/g)": ("phys", lambda L, g: 2 * PI * np.sqrt(L / g), [I(.5, 3), I(5, 15)]),
    "ideal gas n R T/V": ("phys", lambda n, T_, V: 8.314 * n * T_ / V, [I(1, 5), I(1, 5), I(1, 3)]),
    "Snell n2 = n1 sin t1/sin t2": ("phys", lambda n1, t1, t2: n1 * np.sin(t1) / np.sin(t2), [I(1, 2), I(.2, 1.4), I(.2, 1.4)]),
    "relativistic m0/sqrt(1-v^2/c^2)": ("phys", lambda m0, v, c: m0 / np.sqrt(1 - v ** 2 / c ** 2), [I(.5, 3), I(.1, .9), I(1, 2)]),
    "Gaussian exp(-x^2/2)": ("phys", lambda x: np.exp(-x ** 2 / 2), [I(.1, 3)]),
    "I.6.2 normal(th; sig)": ("phys", lambda t, s: np.exp(-(t / s) ** 2 / 2) / (np.sqrt(2 * PI) * s), [I(.1, 3), I(.5, 2)]),
    "Doppler f0 c/(c - v)": ("phys", lambda f0, v, c: f0 * c / (c - v), [I(1, 5), I(.1, .9), I(1, 2)]),
    "centripetal m v^2/r": ("phys", lambda m, v, r: m * v ** 2 / r, [I(1, 5), I(1, 5), I(1, 3)]),
    "spring k x^2/2": ("phys", lambda k, x: k * x ** 2 / 2, [I(1, 5), I(.5, 3)]),
    "projectile v^2 sin(2 th)/g": ("phys", lambda v, t, g: v ** 2 * np.sin(2 * t) / g, [I(1, 5), I(.1, 1.4), I(5, 15)]),
    "Stefan-Boltzmann 5.67 A T^4": ("phys", lambda A, T_: 5.67 * A * T_ ** 4, [I(1, 3), I(.5, 2)]),
    "Lorentz q (E + v B)": ("phys", lambda q, E, v, B: q * (E + v * B), [I(1, 5)] * 4),
    "sin x": ("phys", lambda x: np.sin(x), [I(.5, 3)]),
    "oscillator A cos(1.5 t)": ("phys", lambda A, t: A * np.cos(1.5 * t), [I(1, 3), I(0, 6)]),
    "damped exp(-0.3 t) cos(2 t)": ("phys", lambda t: np.exp(-.3 * t) * np.cos(2 * t), [I(0, 10)]),
    "x^2 + y^2": ("phys", lambda x, y: x ** 2 + y ** 2, [I(.5, 3)] * 2),
    "distance sqrt(x^2 + y^2)": ("phys", lambda x, y: np.sqrt(x ** 2 + y ** 2), [I(.5, 3)] * 2),
    "Planck nu^3/(exp(nu/T) - 1)": ("phys", lambda nu, T_: nu ** 3 / (np.exp(nu / T_) - 1), [I(.5, 5), I(1, 3)]),
    "Michaelis-Menten 2 S/(0.5 + S)": ("bio", lambda S: 2 * S / (.5 + S), [I(.05, 5)]),
    "Hill n=2 1.5 S^2/(1 + S^2)": ("bio", lambda S: 1.5 * S ** 2 / (1 + S ** 2), [I(.1, 4)]),
    "Hill n=3 S^3/(1.2^3 + S^3)": ("bio", lambda S: S ** 3 / (1.2 ** 3 + S ** 3), [I(.1, 4)]),
    "Monod 0.8 S/(2 + S)": ("bio", lambda S: .8 * S / (2 + S), [I(.1, 10)]),
    "logistic 10/(1 + 9 exp(-0.8 t))": ("bio", lambda t: 10 / (1 + 9 * np.exp(-.8 * t)), [I(0, 10)]),
    "Gompertz 5 exp(-3 exp(-0.5 t))": ("bio", lambda t: 5 * np.exp(-3 * np.exp(-.5 * t)), [I(0, 10)]),
    "allometric 3.4 M^0.75": ("bio", lambda M_: 3.4 * M_ ** .75, [I(.5, 50)]),
    "Arrhenius 5 exp(-4/T)": ("bio", lambda T_: 5 * np.exp(-4 / T_), [I(1, 5)]),
    "Q10 2 * 2.3^((T-20)/10)": ("bio", lambda T_: 2 * 2.3 ** ((T_ - 20) / 10), [I(5, 35)]),
    "half-life N0 2^(-t/tau)": ("bio", lambda N0, t, tau: N0 * 2 ** (-t / tau), [I(1, 5), I(0, 10), I(1, 5)]),
    "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)": ("bio", lambda S, I_: 2 * S / (.5 * (1 + I_ / .3) + S), [I(.05, 5), I(0, 2)]),
    "Lineweaver-Burk 1/v = 0.25/S + 0.5": ("bio", lambda S: .25 / S + .5, [I(.1, 5)]),
    "Haldane 2 S/(0.5 + S + S^2/3)": ("bio", lambda S: 2 * S / (.5 + S + S ** 2 / 3), [I(.05, 8)]),
    "Henderson-Hasselbalch 4.76 + log10(A/HA)": ("bio", lambda A, HA: 4.76 + np.log10(A / HA), [I(.1, 2), I(.1, 2)]),
    "Nernst 0.0862 T ln(Co/Ci)": ("bio", lambda T_, co, ci: .0862 * T_ * np.log(co / ci), [I(200, 400), I(2, 10), I(.1, 1)]),
    "Bateman 5(exp(-0.2 t) - exp(-1.5 t))": ("bio", lambda t: 5 * (np.exp(-.2 * t) - np.exp(-1.5 * t)), [I(.1, 15)]),
}
N, LVL = 300, (.01, .05)
f_of = lambda name, X: T[name][1](*X.T)

def data(name, lvl, seed, n=N):
    _, f, box = T[name]; rng = np.random.default_rng(seed); lo, hi = np.array(box, float).T
    X = rng.uniform(lo, hi, (n, len(box))); fx = f(*X.T); y = fx + lvl * np.sqrt(np.mean(fx ** 2)) * rng.standard_normal(n)
    Xg = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box)))
    return X, y, Xg, f(*Xg.T)

def close(mu, fg, term=np.inf):
    return bool(np.all(np.isfinite(mu)) and np.abs(mu - fg).max() < 1e-6 * np.abs(fg).max() and term > 1e-6)

def refit_sympy(expr, xs, Xg, fg):  # refit every Float in expr to the noiseless target; recovered?
    consts = sorted(expr.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(consts) + 1}")
    g = sp.lambdify([cs, xs], expr.subs(dict(zip(consts, cs))), "numpy")
    with np.errstate(all="ignore"):
        res = lambda k: np.broadcast_to(np.asarray(g(list(k) + [0], list(Xg.T)), float), fg.shape) - fg
        k0 = [float(c) for c in consts]; ok = bool(consts) and np.all(np.isfinite(res(k0)))
        mu = res(least_squares(res, k0, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=5000).x if ok else k0) + fg
    return close(mu, fg)

def run_wide(X, y, Xg, fg):
    import wide_eml as W
    p = X.shape[1]; lib = W.library(X, 3 if p == 1 else 2, mono=min(3, p)); K = len(lib["trees"])
    post, _ = W.posterior(X, y, lib, B=min(200, K * (K - 1) // 4))  # wide_eml.screen pairs (k, k) when it has < B finite pairs
    mu, term = W.refit(post[0], lib, Xg, fg)
    return dict(recovered=close(mu, fg, term), expr=str(W.to_sympy(post[0], lib, p)), mass=round(post[0]["mass"], 3))

def run_macro(X, y, Xg, fg, trig=True):
    import macro_eml as M
    post = M.posterior(X, y, trig=trig); d = post[0]; mu, term, _ = M.refit(d, Xg, fg); rec = close(mu, fg, term)
    out = dict(recovered=rec, expr=M.formula(d), mass=round(d["mass"], 3), snapped={str(k): str(v) for k, v in d["fixed"].items()},
               nconst=len(d["z"]), top3=[(round(e["mass"], 3), M.formula(e)) for e in post[:3]])
    if rec: out["coef"] = M.coef_posterior(d, X, y, Xg, fg)
    return out

def sindy_lib(X, pi=False):
    import pysindy as ps
    fns = [lambda x: np.sin(x), lambda x: np.cos(x), lambda x: np.exp(x), lambda x: np.log(x), lambda x: 1 / x]
    names = [lambda s: f"sin({s})", lambda s: f"cos({s})", lambda s: f"exp({s})", lambda s: f"log({s})", lambda s: f"1/({s})"]
    lib = ps.PolynomialLibrary(degree=2 if pi else 3) if pi else ps.ConcatLibrary([ps.PolynomialLibrary(degree=3), ps.CustomLibrary(fns, names)])
    with np.errstate(all="ignore"): Th = lib.fit_transform(X)
    nm = lib.get_feature_names([f"x{j}" for j in range(X.shape[1])])
    ok = np.isfinite(Th).all(0) & (np.abs(Th).max(0) < 1e8)
    return np.asarray(Th)[:, ok], [n.replace("^", "**").replace(" ", "*") for n, o in zip(nm, ok) if o]

def bic(y, mu, k): return len(y) * np.log(np.mean((y - mu) ** 2) + 1e-300) + k * np.log(len(y))

def run_sindy(X, y, Xg, fg):
    """STLSQ (normalized columns) on polynomial(3) + {sin, cos, exp, log, 1/x}; threshold picked by BIC."""
    import pysindy as ps
    Th, nm = sindy_lib(X); best = None
    for thr in (1e-3, 3e-3, 1e-2, .03, .1, .3, 1, 3):
        c = ps.STLSQ(threshold=thr, alpha=1e-6, normalize_columns=True).fit(Th, y[:, None]).coef_[0]
        b = bic(y, Th @ c, np.sum(c != 0))
        if best is None or b < best[0]: best = (b, c)
    xs = sp.symbols(f"x0:{X.shape[1]}", positive=True); loc = {f"x{j}": s for j, s in enumerate(xs)}
    expr = sum(sp.Float(ci) * sp.sympify(n, locals=loc) for ci, n in zip(best[1], nm) if ci != 0)
    return dict(recovered=bool(expr != 0) and refit_sympy(sp.sympify(expr), xs, Xg, fg), expr=str(expr), nterms=int(np.sum(best[1] != 0)))

def run_sindy_pi(X, y, Xg, fg):
    """SINDy-PI (Kaheman et al. 2020, pysindy.SINDyPI, cvxpy L1) on the implicit library [Theta(x), y Theta(x)],
    Theta = polynomial(2), left-hand side y:  y = Theta xi + y Theta eta  ->  y = Theta xi / (1 - Theta eta).
    Coefficients below 1e-3 x max are dropped, lambda picked by BIC of the rational refit on the data."""
    import pysindy as ps
    Th, nm = sindy_lib(X, pi=True); A = np.c_[Th, y[:, None] * Th]; k = len(nm) + nm.index("1")  # lhs: the column y*1
    xs = sp.symbols(f"x0:{X.shape[1]}", positive=True); loc = {f"x{j}": s for j, s in enumerate(xs)}; F = [sp.sympify(n, locals=loc) for n in nm]
    best = None
    for lam in (1e-4, 1e-3, 1e-2, .1, 1):
        opt = ps.SINDyPI(reg_weight_lam=lam, model_subset=[k], tol=1e-8, max_iter=20000)
        with contextlib.redirect_stdout(io.StringIO()): opt.fit(A, A)
        c = opt.coef_[k]; c = np.where(np.abs(c) > 1e-3 * np.abs(c).max(), c, 0); nt = len(F)
        num = sum(sp.Float(c[i]) * F[i] for i in range(nt) if c[i]); den = 1 - sum(sp.Float(c[nt + i]) * F[i] for i in range(nt) if c[nt + i] and i != k - nt)
        if num == 0: continue
        expr = num / den; g = sp.lambdify([xs], expr, "numpy")
        with np.errstate(all="ignore"): mu = np.broadcast_to(np.asarray(g(list(X.T)), float), y.shape)
        b = bic(y, mu, np.sum(c != 0)) if np.isfinite(mu).all() else np.inf
        if best is None or b < best[0]: best = (b, expr, int(np.sum(c != 0)))
    if best is None: return dict(recovered=False, expr="0", nterms=0)
    return dict(recovered=refit_sympy(best[1], xs, Xg, fg), expr=str(best[1]), nterms=best[2])

def run_gplearn(X, y, Xg, fg, seed=0):
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function
    pexp = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1)
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", pexp),
                          random_state=seed, n_jobs=1).fit(X, y)
    xs = sp.symbols(f"X0:{X.shape[1]}", positive=True)
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: sp.Integer(1) if b == 0 else a / b,
               sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.Integer(0) if a == 0 else sp.log(sp.Abs(a)), sin=sp.sin, cos=sp.cos,
               inv=lambda a: sp.Integer(1) if a == 0 else 1 / a, exp=sp.exp, **{str(s): s for s in xs})
    expr = sp.sympify(eval(str(m._program), {"__builtins__": {}}, ops))
    return dict(recovered=refit_sympy(expr, xs, Xg, fg), expr=str(expr), length=int(m._program.length_))

def job(args):
    method, name, lvl, seed = args; X, y, Xg, fg = data(name, lvl, seed); t = time.time()
    r = (run_gplearn(X, y, Xg, fg, seed=seed) if method == "gplearn" else
         dict(wide=run_wide, macro=run_macro, sindy=run_sindy, sindy_pi=run_sindy_pi,
              macro_notrig=lambda *a: run_macro(*a, trig=False))[method](X, y, Xg, fg))
    return json.dumps(dict(target=name, group=T[name][0], p=X.shape[1], noise=lvl, seed=seed, method=method, secs=round(time.time() - t, 1), **r))

METHODS = dict(wide="wide EML\n(pure lib + mono)", macro="macro\ngrammar", sindy="SINDy\n(STLSQ)", sindy_pi="SINDy-PI\n(implicit)", gplearn="gplearn")
EXAMPLES = ["Michaelis-Menten 2 S/(0.5 + S)", "Hill n=2 1.5 S^2/(1 + S^2)", "pendulum 2pi sqrt(L/g)",
            "relativistic m0/sqrt(1-v^2/c^2)", "gravity G m1 m2/r^2", "Gaussian exp(-x^2/2)"]

def example(name):  # macro fit at 5% noise, seed 0: data, fitted mean on a grid / at the data, coefficient posterior
    import macro_eml as M
    X, y, Xg, fg = data(name, .05, 0); d = M.posterior(X, y)[0]; c = M.coef_posterior(d, X, y, Xg, fg)
    xs = np.linspace(*T[name][2][0], 200)[:, None] if X.shape[1] == 1 else X
    mu, term, _ = M.refit(d, Xg, fg)
    return dict(rec=close(mu, fg, term), X=X, y=y, xs=xs, mu=M.mean(d["cols"], d["z"], d["link"], xs), f=f_of(name, xs), expr=M.formula(d), coef=c,
                names=["a"] + [f"b{j + 1}" for j in range(len(d["cols"]))] + [f"c{j + 1}" for j in range(len(d["z"]) - 1 - len(d["cols"]))])

def table():  # markdown: recovered / 6 per method; macro: median coefficient error, 90% coverage, median seconds
    R = {m: [json.loads(l) for l in open(f"results/classic_{m}.jsonl")] for m in METHODS}
    print("| equation | " + " | ".join(METHODS) + " | macro coef. rel. err (median) | macro 90% coverage | posterior | macro s/run |")
    print("|---" * (len(METHODS) + 5) + "|")
    for n in T:
        rec = {m: [r for r in R[m] if r["target"] == n] for m in METHODS}; mc = [r["coef"] for r in rec["macro"] if "coef" in r]
        cov = [c for x in mc for c in x["covered"]]; how = sorted({x["how"] for x in mc})
        tail = (f"{np.median([x['rel_err'] for x in mc]):.2g} | {np.mean(cov):.2f} ({len(cov)}) | {'/'.join(how)}" if mc else "– | – | –")
        print(f"| {n} | " + " | ".join(f"{sum(r['recovered'] for r in rec[m])}/{len(rec[m])}" for m in METHODS)
              + f" | {tail} | {np.median([r['secs'] for r in rec['macro']]):.0f} |")
    for m in METHODS: print(m, sum(r["recovered"] for r in R[m]), "/", len(R[m]), " median s", np.median([r["secs"] for r in R[m]]))
    cov = [c for r in R["macro"] if "coef" in r for c in r["coef"]["covered"]]
    for how in ("laplace", "nuts"):
        c = [v for r in R["macro"] if r.get("coef", {}).get("how") == how for v in r["coef"]["covered"]]; print(how, "coverage", np.mean(c), len(c))

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, multiprocessing as mp
    R = [json.loads(l) for m in METHODS for l in open(f"results/classic_{m}.jsonl")]
    names = list(T); H = np.full((len(names), len(METHODS)), np.nan)
    for i, n in enumerate(names):
        for j, m in enumerate(METHODS):
            r = [x["recovered"] for x in R if x["target"] == n and x["method"] == m]
            if r: H[i, j] = np.mean(r)
    fig, ax = plt.subplots(figsize=(7.5, 13)); im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(METHODS)):
            if np.isfinite(H[i, j]): ax.text(j, i, f"{round(6 * H[i, j])}", ha="center", va="center", fontsize=8, color="white" if H[i, j] > .6 else "black")
    tot = np.nansum(H, 0) * 6
    ax.set_xticks(range(len(METHODS)), [f"{v}\n{int(t)}/{6 * len(names)}" for v, t in zip(METHODS.values(), np.round(tot))], fontsize=8)
    ax.set_yticks(range(len(names)), [("[bio] " if T[n][0] == "bio" else "") + n for n in names], fontsize=7)
    ax.set_title("Exact recovery (runs of 6: 2 noise levels x 3 seeds)", fontsize=10); fig.colorbar(im, shrink=.4, label="fraction recovered")
    fig.tight_layout(); fig.savefig("figures/classic_recovery.png", dpi=130); plt.close(fig)
    with mp.get_context("spawn").Pool(3) as pool: E = pool.map(example, EXAMPLES)
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for ax, n, e in zip(axs.ravel(), EXAMPLES, E):
        if e["X"].shape[1] == 1:
            ax.plot(e["X"][:, 0], e["y"], ".", ms=3, color="0.6", label="data (5% noise)"); ax.plot(e["xs"][:, 0], e["f"], "k-", lw=3, alpha=.3, label="truth")
            ax.plot(e["xs"][:, 0], e["mu"], "C3--", lw=1.5, label="top formula"); ax.set_xlabel("x1")
        else:
            ax.plot(e["f"], e["y"], ".", ms=3, color="0.6", label="data vs truth"); ax.plot(e["f"], e["mu"], "C3.", ms=2, label="fit vs truth")
            ax.set_xlabel("true f"); ax.set_ylabel("y")
        c = e["coef"]; txt = [f"{k}: {m:.4g} [{lo:.4g}, {hi:.4g}] true {t:.4g}" for k, m, lo, hi, t in zip(e["names"], c["q50"], c["q05"], c["q95"], c["true"])]
        ax.text(.02, .98, f"{c['how']} 90% intervals\n" + "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7, family="monospace")
        ax.set_title(f"{n}{'' if e['rec'] else '  [NOT recovered: true = best params of this wrong structure]'}\n{e['expr'][:70]}", fontsize=8); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig("figures/classic_examples.png", dpi=120)

if __name__ == "__main__":
    if sys.argv[1] == "plot": plot(); sys.exit()
    if sys.argv[1] == "table": table(); sys.exit()
    import multiprocessing as mp
    method, names = sys.argv[1], sys.argv[2:] or list(T)
    jobs = [(method, n, l, s) for s in range(3) for l in LVL for n in names]  # consecutive jobs = different targets (memory)
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for line in pool.imap(job, jobs): print(line, flush=True)
