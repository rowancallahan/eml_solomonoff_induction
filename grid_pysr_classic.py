"""PySR (rand_base.pysr unchanged, with sin and cos) on the 240 classic-suite runs, 120 reference-host seconds per fit, scored by rand_base.score.
usage: python grid_pysr_classic.py check | run   (4 single-threaded workers, resumable) -> results/grid_pysr_classic.jsonl
front = model.equations_ (expr, loss, complexity); exact / expr = PySR's default "best" pick.
host_factor = wall time of `rand_like.py fair_term 109` with 4 busy processes / 20.3 s; redone at start and hourly."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHON_JULIACALL_THREADS", "JULIA_NUM_GC_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np, sympy as sp, multiprocessing as mp
import rand_base as RB, grid_v2 as GV, bench_classic as BC
PATH, REF, BUDGET = "results/grid_pysr_classic.jsonl", 20.3, 120
TRUTH = dict(zip(BC.T, """6.674*x1*x2/square(x3)
x1*x2/(12.56637*x3*square(x4))
0.5*x1*square(x2)
9.81*x1*x2
6.674*x1*x2/x3
6.283185*sqrt(x1*square(x1)/(6.674*x2))
6.283185*sqrt(x1/x2)
8.314*x1*x2/x3
x1*sin(x2)/sin(x3)
x1/sqrt(1.0 - square(x2/x3))
exp(square(x1)*-0.5)
exp(square(x1/x2)*-0.5)*0.3989423/x2
x1*x3/(x3 - x2)
x1*square(x2)/x3
0.5*x1*square(x2)
square(x1)*sin(2.0*x2)/x3
5.67*x1*square(square(x2))
x1*(x2 + x3*x4)
sin(x1)
x1*cos(x2*1.5)
exp(x1*-0.3)*cos(x1*2.0)
square(x1) + square(x2)
sqrt(square(x1) + square(x2))
x1*square(x1)/(exp(x1/x2) - 1.0)
2.0 - 1.0/(x1 + 0.5)
1.5 - 1.5/(square(x1) + 1.0)
1.0 - 1.728/(x1*square(x1) + 1.728)
0.8 - 1.6/(x1 + 2.0)
10.0/(exp(2.197225 - 0.8*x1) + 1.0)
5.0*exp(exp(x1*-0.5)*-3.0)
3.4*exp(0.75*log(x1))
5.0*exp(-4.0/x1)
2.0*exp((x1 - 20.0)*0.08329091)
x1*exp(x2/x3*-0.6931472)
2.0*x1/(x1 + 1.666667*x2 + 0.5)
0.25/x1 + 0.5
2.0*x1/(0.5 + x1 + square(x1)*0.3333333)
log(x1/x2)*0.4342945 + 4.76
x1*0.0862*log(x2/x3)
5.0*(exp(x1*-0.2) - exp(x1*-1.5))""".split("\n"), strict=True))
WRONG = {"gravity G m1 m2/r^2": "6.674*x1*x2/(x3*square(x3))", "kinetic m v^2/2": "0.5*x1*x2*square(x2)", "Stefan-Boltzmann 5.67 A T^4": "5.67*x1*x2*square(x2)", "allometric 3.4 M^0.75": "3.4*sqrt(x1)",
         "sin x": "sin(square(x1))", "Hill n=3 S^3/(1.2^3 + S^3)": "1.0 - 1.728/(square(x1) + 1.728)", "Kepler T = 2pi sqrt(a^3/(G M))": "6.283185*sqrt(square(x1)/(6.674*x2))"}

def parse(e, p): return sp.sympify(e, locals={f"x{j + 1}": s for j, s in enumerate(RB.SYM(p))} | dict(square=lambda a: a ** 2))
def problem(name, lvl, seed):
    X, y, _, Xg, fg, tol = GV.data("classic", f"{name}|{lvl}", seed); assert tol == 1e-6 and len(fg) == 2000
    return X, y, dict(X=X, Xt=Xg, ft=fg, terms=[name], truth=TRUTH[name], meta=dict(fam="law", seed=seed))
def check():
    for name in BC.T:
        for lvl in BC.LVL:
            for k in range(3):
                X, _, D = problem(name, lvl, k); ok, err, _ = RB.score(parse(TRUTH[name], X.shape[1]), D); assert ok, (name, lvl, k, err)
    for name, e in WRONG.items(): X, _, D = problem(name, .01, 0); assert not RB.score(parse(e, X.shape[1]), D)[0], name
    x = RB.SYM(2); X = np.random.default_rng(0).uniform(1, 3, (2000, 2))  # +c and -c in one expression
    for f, e in ((lambda a, b: (a + 1.5) / (b - 1.5 + 2) + np.exp(-1.5 * a) - 1.5, "(x1 + 1.5)/(x2 - 1.5 + 2.0) + exp(x1*-1.5) - 1.5"), (lambda a, b: np.sin(a * 2.5) * (b - 2.5) + 2.5, "sin(x1*2.5)*(x2 + -2.5) + 2.5")):
        D = dict(X=X, Xt=X, ft=f(*X.T)); assert RB.score(parse(e, 2), D)[0], e
        assert not RB.score(parse(e.replace("x2", "square(x2)"), 2), D)[0], e
    print("check ok: 240 truths accepted,", len(WRONG) + 2, "wrong expressions rejected", flush=True)

def capture():  # rand_base.pysr returns expressions only: keep the fitted model for its front
    import pysr; R, orig = pysr.PySRRegressor, pysr.PySRRegressor.fit
    def f(self, *a, **k): R.last = self; return orig(self, *a, **k)
    R.fit = f
def front():
    import pysr; Q = pysr.PySRRegressor.last.equations_
    return [dict(expr=e, loss=float(l), complexity=int(c)) for e, l, c in zip(Q["equation"], Q["loss"], Q["complexity"])]
def warm():
    capture()
    rng = np.random.default_rng(os.getpid()); X = rng.uniform(1, 2, (300, 2)); RB.BUDGET = 20; RB.pysr(X, np.sin(X[:, 0]) * X[:, 1], 0)
def busy(secs): X = np.random.default_rng(1).uniform(1, 2, (300, 3)); RB.BUDGET = secs; RB.pysr(X, np.random.default_rng(2).standard_normal(300), 1)
def cal():
    time.sleep(3); t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], capture_output=True, check=True); return (time.time() - t) / REF
def fit(name, lvl, seed, F):
    X, y, D = problem(name, lvl, seed); RB.BUDGET = BUDGET * F; t = time.time(); E = RB.pysr(X, y, seed); raw = time.time() - t; P = front(); assert len(E) == len(P) + 1
    np.seterr(all="ignore"); Q = [RB.score(e, D) for e in E]
    return dict(suite="classic", case=f"{name}|{lvl}", seed=seed, method="pysr", budget=BUDGET, trig=name in TRIG, secs_raw=round(raw, 1), host_factor=round(F, 3), secs=round(raw / F, 1),
                exact=Q[0][0], front_exact=any(q[0] for q in Q), maxerr=Q[0][1], expr=str(E[0]), truth=TRUTH[name], front=P)
TRIG = [n for n, e in TRUTH.items() if "sin(" in e or "cos(" in e]; assert len(TRIG) == 5

def run():
    done = {(r["case"], r["seed"]): "front" in r for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else {}
    J = [j for j in GV.jobs("classic") if not done.get(j)]; J.sort(key=lambda j: j in done)  # missing rows first, then reruns of rows without a front
    todo = [(c.split("|")[0], float(c.split("|")[1]), k) for c, k in J]; assert all(l > 0 for _, l, _ in todo); print("todo", len(todo), flush=True)
    with mp.get_context("spawn").Pool(4, initializer=warm) as P, open(PATH, "a") as f:
        b = [P.apply_async(busy, (90,)) for _ in range(3)]; F = P.apply_async(cal).get(); [a.get() for a in b]
        last, live, c = time.time(), [], None; print("host factor", round(F, 3), time.ctime(), flush=True)
        while todo or live or c:
            while len(live) + bool(c) < 4 and (todo or time.time() - last > 3600 and c is None and live):
                if time.time() - last > 3600 and c is None: c = P.apply_async(cal); last = time.time()
                else: live.append(P.apply_async(fit, (*todo.pop(0), F)))
            time.sleep(1)
            if c and c.ready(): F, c = c.get(), None; print("host factor", round(F, 3), time.ctime(), flush=True)
            for a in [a for a in live if a.ready()]: f.write(json.dumps(a.get(), default=lambda o: o.item()) + "\n"); f.flush(); live.remove(a)
    tidy(); print("finished", time.ctime())
def tidy():  # one row per run, with a front; superseded rows go to *_nofront.jsonl
    R = [json.loads(l) for l in open(PATH)]; new = {(r["case"], r["seed"]): r for r in R if "front" in r}; assert len(new) == 240
    open(PATH.replace(".jsonl", "_nofront.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in R if "front" not in r)
    open(PATH, "w").writelines(json.dumps(new[j]) + "\n" for j in GV.jobs("classic"))

if __name__ == "__main__": dict(check=check, run=run)[sys.argv[1]]()
