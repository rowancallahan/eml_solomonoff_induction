"""gplearn on the grid cells no runner had (nguyen, linreg), 120 s, bench_classic.run_gplearn settings, full equations.  usage: python gap_gplearn.py SUITE
The formula is written with real (not positive) symbols. gplearn's protected div / log / inv are written unprotected: a row where the formula does not reproduce the fitted
model on the held-out points gets `differs` (and is not a good row)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, signal, subprocess, tempfile, multiprocessing, numpy as np, sympy as sp
repo = os.getcwd(); d = tempfile.mkdtemp(); subprocess.run(f"git archive origin/grid-mae | tar -x -C {d}", shell=True, check=True)
subprocess.run(f"git show origin/grid-operon-gplearn:bl_grid.py > {d}/bl_grid.py; git show origin/grid-operon-gplearn:baselines_fm.py > {d}/baselines_fm.py", shell=True, check=True); sys.path.insert(0, d)
import grid_mae as G, bl_grid as B
os.chdir(d); import data_papers; os.chdir(repo)

class Timeout(BaseException): pass
def alarm(*_): raise Timeout

def formula(program, p):
    xs = sp.symbols(f"x1:{p + 1}", real=True)
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b, sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.log(sp.Abs(a)),
               sin=sp.sin, cos=sp.cos, inv=lambda a: 1 / a, exp=sp.exp, **{f"X{j}": s for j, s in enumerate(xs)})
    return sp.sympify(eval(program, {"__builtins__": {}}, ops))

def full(prog):  # str(program) rounds constants to 3 decimals: rebuild it from the node list at full precision
    it = iter(prog.program)
    def walk():
        n = next(it)
        if isinstance(n, int): return f"X{n}"
        if isinstance(n, float): return repr(n)
        return f"{n.name}({', '.join(walk() for _ in range(n.arity))})"
    return walk()

def job(a):
    from gplearn.genetic import SymbolicRegressor; from gplearn.functions import make_function
    suite, case, seed = a; np.seterr(all="ignore"); X, y, pts = G.data(suite, case, seed); row = dict(suite=suite, case=case, seed=seed, method="gplearn", budget=120)
    pexp = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1); signal.signal(signal.SIGALRM, alarm); signal.alarm(130); t = time.time()
    base = [np.abs(f - np.median(y)).mean() for _, f in pts]
    try:  # the only handled failure: the time cap, which is a result of the method
        m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", pexp), random_state=seed, n_jobs=1).fit(X, y)
        e = formula(full(m._program), X.shape[1]); row["secs"] = round(time.time() - t, 1); signal.alarm(0)
    except Timeout:
        return row | dict(secs=130, expr="", exact=False, status="timeout", in_=1, ex=1)
    eq = str(e); f = G.formula(eq, "x1"); P = [f(Z) for Z, _ in pts]; M = [np.abs(q - tr).mean() for q, (_, tr) in zip(P, pts)]
    differs = not all(np.allclose(q, m.predict(Z), rtol=1e-6, atol=1e-9) for q, (Z, _) in zip(P, pts))
    row |= dict(expr=eq, status="ok" if e.free_symbols else "empty", differs=differs, exact=bool(e.free_symbols) and B.exact(e, pts[0][0], pts[0][1], 1e-6))
    for k, mae, b in zip(("in", "ex"), M, base): row |= {f"mae_{k}": float(mae) if np.isfinite(mae) else None, ("in_" if k == "in" else "ex"): float(mae / b) if np.isfinite(mae) else 1}
    return row

if __name__ == "__main__":
    suite = sys.argv[1]; path = f"results/grid_gplearn_{suite}.jsonl"
    want = [(suite, r["case"], int(r["seed"])) for r in __import__("csv").DictReader(open("results/missing_runs.csv")) if r["suite"] == suite and r["method"] == "gplearn"]
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    with multiprocessing.get_context("fork").Pool(3, maxtasksperchild=1) as P, open(path, "a") as out:
        for r in P.imap_unordered(job, [w for w in want if w[1:] not in done]): print(json.dumps(r), file=out, flush=True)
