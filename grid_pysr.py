"""PySR with the full operator set on the grid suites. usage: python grid_pysr.py check | run  (resumable) -> results/grid_pysr_SUITE.jsonl
Fit = rand_base.pysr unchanged, 120 s * host_factor raw per fit, 4 worker processes, 1 thread each, one warm-up fit per worker and loss.  secs = secs_raw / host_factor.
exact / front_exact: rand_base.score (refit on the suite's noise-free points), PySR's selected formula / any front member, at the suite's tolerance.
poisson has two methods: pysr (squared error) and pysr_poisson = LossFunctions.jl PoissonLoss (log link: mu = exp(formula)) plus the data-only term t*log(t) - t,
which keeps the loss >= 0 so that PySR's default log loss_scale and "best" selection still apply.
front: every member of model.equations_ (expr as PySR prints it, variables x1.., Float32 constants; pysr_poisson wrapped in exp so every expr is mu; loss as PySR minimised it).
nguyen: criterion of grid_v2: max |formula - f| < 1% of max |f| on the noise-free points, NO refit; evaluated with real (not positive) symbols as inputs can be negative.
Rows without a front (first pass) are rerun after everything that has no row at all.
host_factor = time of `rand_like.py fair_term 109` / 20.3, at the start (4 in parallel) and hourly (in one of the 4 slots)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS"): os.environ[v] = "1"
import sys, json, time, functools, subprocess, multiprocessing as mp, numpy as np, sympy as sp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import rand_base as R, grid_v2 as G
SUITES, REF = ("odd", "autofe", "poisson", "wide", "nguyen"), 20.3
RERUN = ("poisson", "odd", "autofe", "wide", "nguyen")
POISSON = "poisson_dev(p, t) = exp(p) - t * p + (t > 0 ? t * log(t) - t : zero(t))"
C3 = "1 + 1.2*x4 + -0.8*x5 + 1.6*x6"; LIN = "1 + 2*x1 + -1.5*x2 + x3"
TRUTH = dict(
    odd={"lin+1.5x1x2": C3 + " + 1.5*x1*x2", "lin+x1x2x3": C3 + " + x1*x2*x3", "x1/x2+x3": "x1/x2 + x3", "exp(.5x1)+x2x3": "exp(0.5*x1) + x2*x3", "ln(x1)*x2": "log(x1)*x2", "x1^2*x2-x3": "square(x1)*x2 - x3",
         "x1x2/x3^2": "x1*x2/square(x3)", "3lin+2inter": "1 + 1.5*x1 + -1.0*x2 + 0.8*x3 + 1.5*x4*x5 + -1.2*x6*x7"},
    autofe={"linear": LIN, "lin+x1x2": LIN + " + 1.5*x1*x2", "lin+x3/x4": LIN + " + 2*x3/x4", "lin+exp": LIN + " + 2*exp(-x2)", "lin+ln": LIN + " + 2*log(x3)", "gravity": "6.674*x1*x2/square(x3)", "single-exp": "3*exp(-x1)"},
    poisson={"exp1": "exp(0.5 + 0.8*x1)", "exp2": "exp(0.3 + 0.6*x1 + -0.5*x2)", "inter": "exp(0.5 + 0.5*x1*x2)", "mm": "8*x1/(1 + x1)", "hill2": "10*square(x1)/(1 + square(x1))", "linoff": "2 + 3*x1",
             "sp50a": "exp(0.5 + 0.8*x1 + -0.6*x2 + 0.5*x3)", "sp50b": "exp(0.3 + 0.7*x8 + 0.6*x22 + -0.8*x39)"},
    wide={"x^2": "square(x1)", "x^3": "square(x1)*x1", "sqrt(x)": "sqrt(x1)", "Kepler 2 a^1.5": "2*x1*sqrt(x1)", "Arrhenius 3 exp(-2/T)": "3*exp(-2/x1)", "Gaussian exp(-x^2/2)": "exp(square(x1)*-0.5)", "sin(x)": "sin(x1)",
          "x*y": "x1*x2", "x/y": "x1/x2", "KE m v^2/2": "0.5*x1*square(x2)", "I.6.2 normal(th; sig)": "0.3989422804014327*exp(-0.5*square(x1/x2))/x2", "gravity G m1 m2/r^2": "6.674*x1*x2/square(x3)",
          "ideal gas P V/T": "x1*x2/x3", "KE+PE m v^2/2 + m g h": "0.5*x1*square(x2) + 9.81*x1*x3", "I.10.7 m0/sqrt(1-v^2/c^2)": "x1/sqrt(1 - square(x2)/square(x3))",
          "I.12.2 Coulomb q1 q2/(4 pi eps r^2)": "x1*x2/(12.566370614359172*x3*square(x4))", "I.34.8 q v B/p": "x1*x2*x3/x4", "I.13.12 G m1 m2 (1/r2 - 1/r1)": "6.674*x1*x2*(1/x4 - 1/x3)"})

def parse(s, p): return sp.sympify(s, locals={f"x{j + 1}": v for j, v in enumerate(R.SYM(p))} | dict(square=lambda a: a ** 2))
def data(s, c, k): X, y, _, Xt, ft, tol = G.data(s, c, k); return dict(X=X, y=y, Xt=Xt, ft=ft), tol
def truth(s, c):
    if s == "nguyen": import data_papers as P; t = P.gen(c)[2]; return str(sp.sympify(t, locals={"x0": sp.Symbol("x1"), "x1": sp.Symbol("x2")}))
    return TRUTH[s][c if s in ("odd", "autofe") else c.split("|")[0]]
def passes(e, D, tol): ok, err, _ = R.score(e, D); return bool(ok and err < tol), err

def close(s_, D, tol):  # nguyen: no refit
    p = D["X"].shape[1]; xs = sp.symbols(f"x1:{p + 1}", real=True); e = sp.sympify(s_, locals={f"x{j + 1}": v for j, v in enumerate(xs)} | dict(square=lambda a: a ** 2))
    mu = np.broadcast_to(np.asarray(sp.lambdify(xs, e, "numpy")(*D["Xt"].T), complex), D["ft"].shape); err = float(np.abs(mu - D["ft"]).max() / np.abs(D["ft"]).max()); return bool(err < tol), err if np.isfinite(err) else None

def check():
    np.seterr(all="ignore"); n = w = 0
    for c, k in G.jobs("nguyen"):
        D, tol = data("nguyen", c, k); t = truth("nguyen", c); assert close(t, D, tol)[0], (c, t, close(t, D, tol)); assert not close(f"1.1*({t})", D, tol)[0], c
    for s in SUITES[:4]:
        for c, k in G.jobs(s):
            D, tol = data(s, c, k); p = D["X"].shape[1]; xs = R.SYM(p); e = parse(truth(s, c), p); assert np.allclose(sp.lambdify(xs, e, "numpy")(*D["Xt"].T), D["ft"], rtol=1e-10, atol=1e-12), (s, c)
            off = e.xreplace({a: a * 1.013 for a in e.atoms(sp.Float)})
            for t in (e, off): assert passes(t, D, tol)[0], (s, c, k, t, passes(t, D, tol))
            if s == "poisson" and truth(s, c).startswith("exp("): assert passes(sp.exp(parse(truth(s, c)[4:-1], p)), D, tol)[0], (s, c)  # the log-link form
            inlog = set().union(*[a.free_symbols for a in e.atoms(sp.log)]) if e.atoms(sp.log) else set()
            for x in e.free_symbols - inlog: bad = e.subs(x, x * sp.sqrt(x)); assert not passes(bad, D, tol)[0], (s, c, bad); w += 1
            n += 1
    for s, c, t in [("odd", "lin+1.5x1x2", C3 + " + 1.5*((x1 + 0.8)*x2 + -0.8*x2)"), ("odd", "x1/x2+x3", "(x1 + 2.5)/x2 + -2.5/x2 + x3"), ("autofe", "lin+x1x2", LIN + " + 1.5*((x1 + 2.0)*(x2 + -2.0) + 2.0*x1 + -2.0*x2 + 4.0)")]:
        D, tol = data(s, c, 0); e = parse(t, D["X"].shape[1]); a = e.atoms(sp.Float); assert any(-v in a for v in a), e; assert passes(e, D, tol)[0], (e, passes(e, D, tol))
    print("scorer ok:", n, "true formulas accepted (exact and perturbed constants),", w, "wrong exponents rejected, +c/-c cases accepted")

def fitp(X, y, seed, method):
    import pysr; orig = pysr.PySRRegressor
    if method == "pysr_poisson": pysr.PySRRegressor = functools.partial(orig, elementwise_loss=POISSON)
    fit0 = orig.fit; models = []
    def keep(self, *a, **k): models.append(self); return fit0(self, *a, **k)
    orig.fit = keep; E = R.pysr(X, y, seed); orig.fit = fit0; pysr.PySRRegressor = orig; (m,) = models; poi = method == "pysr_poisson"
    front = [dict(expr=f"exp({q.equation})" if poi else q.equation, loss=float(q.loss), complexity=int(q.complexity)) for q in m.equations_.itertuples()]
    assert len(front) == len(E) - 1; return ([sp.exp(e) for e in E] if poi else E), front, m.get_best()["equation"]
def warm():
    np.seterr(all="ignore"); R.BUDGET = 5; rng = np.random.default_rng(0); X = rng.uniform(1, 2, (100, 2))
    for m in ("pysr", "pysr_poisson"): fitp(X, rng.poisson(3 * X[:, 0]).astype(float), 0, m)
def one(s, c, k, m, F):
    D, tol = data(s, c, k); R.BUDGET = 120 * F; t = time.time(); E, front, best = fitp(D["X"], D["y"], k, m); raw = time.time() - t
    Q = [close(q, D, tol) for q in [best, *(f["expr"] for f in front)]] if s == "nguyen" else [passes(e, D, tol) for e in E]
    return dict(suite=s, case=c, seed=k, method=m, secs_raw=round(raw, 1), host_factor=round(F, 3), secs=round(raw / F, 1), exact=Q[0][0], front_exact=any(q[0] for q in Q), maxerr=Q[0][1], expr=best if s == "nguyen" else str(E[0]), truth=truth(s, c), front=front)
def cal():
    t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], capture_output=True, check=True); return (time.time() - t) / REF

def path(s): return f"results/grid_pysr_{s}.jsonl"
def run():
    done = {(s, r["case"], r["seed"], r["method"], "front" in r) for s in SUITES if os.path.exists(path(s)) for r in map(json.loads, open(path(s)))}
    had = {d[:4] for d in done}; done = {d[:4] for d in done if d[4]}
    todo = [(s, c, k, m) for s in SUITES for c, k in G.jobs(s) for m in (("pysr", "pysr_poisson") if s == "poisson" else ("pysr",)) if (s, c, k, m) not in done]
    todo.sort(key=lambda j: (j in had, (RERUN if j in had else SUITES).index(j[0])))  # stable: job order within a suite
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=warm) as P:
        F = float(np.median([f.result() for f in [P.submit(cal) for _ in range(4)]])); last = time.time(); busy = {}; print("host factor", round(F, 3), "todo", len(todo), flush=True)
        while todo or busy:
            while len(busy) < 4 and todo:
                if time.time() - last > 3600: busy[P.submit(cal)] = "cal"; last = time.time()
                else: j = todo.pop(0); busy[P.submit(one, *j, F)] = j
            for f in wait(busy, return_when=FIRST_COMPLETED).done:
                j = busy.pop(f); r = f.result()
                if j == "cal": F = r; print("host factor", round(F, 3), flush=True)
                else: open(path(r["suite"]), "a").write(json.dumps(r) + "\n"); print(*j, r["exact"], r["front_exact"], r["secs"], flush=True)
    print("done", flush=True)
if __name__ == "__main__": {"check": check, "run": run}[sys.argv[1]]()
