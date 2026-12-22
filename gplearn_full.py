"""gplearn with full-precision constants (stored gplearn columns round them to 3 decimals: str(program)). Settings of the classic gplearn column (bench_classic.run_gplearn:
defaults, no time cap, random_state = seed; bl_grid used seed 0 for its suites and is matched). SUITE: classic (40 x 2 noise x 3 seeds = 240) or a bl_grid suite (wide, odd, autofe).
usage: python gplearn_full.py SUITE >> results/grid_gplearn_SUITE.jsonl   (4 processes, resumable)
recovered = bench_classic.refit_sympy (classic only, its column's criterion); exact = bl_grid.exact at the suite's tol (also no dead constants); differs = the formula does not reproduce
gplearn's own prediction (protected div / log / inv written unprotected); status invalid = the formula contains 1/0 (zoo) or nan."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, itertools, multiprocessing, numpy as np, sympy as sp
import bench_classic as BC, bl_grid as G, baselines_fm as F

def full(prog):  # gplearn program -> infix call string, constants with repr (full precision)
    it = iter(prog.program)
    def walk():
        n = next(it)
        return f"X{n}" if isinstance(n, int) else repr(n) if isinstance(n, float) else f"{n.name}({', '.join(walk() for _ in range(n.arity))})"
    return walk()

def job(a):
    from gplearn.genetic import SymbolicRegressor; from gplearn.functions import make_function
    suite, case, seed = a; np.seterr(all="ignore")
    if suite == "classic": name, lvl = case; X, y, Xg, fg = BC.data(name, lvl, seed); Xt, ft, tol, ext, rs = Xg, fg, 1e-6, {}, seed
    else: X, y, Xg, fg, Xt, ft, tol, ext = G.data(suite, case, seed); rs = 0
    p = X.shape[1]; xs = F.SYM(p)
    pexp = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1); t = time.time()
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", pexp), random_state=rs, n_jobs=1).fit(X, y); secs = time.time() - t
    ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b, sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.log(sp.Abs(a)),
               sin=sp.sin, cos=sp.cos, inv=lambda a: 1 / a, exp=sp.exp, **{f"X{j}": s for j, s in enumerate(xs)})
    e = sp.sympify(eval(full(m._program), {"__builtins__": {}}, ops)); ok = bool(e.free_symbols) and not e.has(sp.zoo, sp.nan, sp.oo, -sp.oo)
    differs = not np.allclose(np.asarray(F.lam(e, p)(Xg), float), m.predict(Xg), rtol=1e-6, atol=1e-9) if ok else True
    key = dict(target=case[0], noise=case[1]) if suite == "classic" else dict(case=case); st = "ok" if ok else "empty" if not e.free_symbols else "invalid"
    return json.dumps(dict(suite=suite, **key, seed=seed, method="gplearn", secs=round(secs, 1), expr=str(e), status=st, differs=differs, exact=int(ok and G.exact(e, Xg, fg, tol)),
                           r2=G.r2(F.lam(e, p), Xt, ft) if ok else None, **({"recovered": ok and BC.refit_sympy(e, xs, Xg, fg)} if suite == "classic" else {}),
                           **{f"r2_{k}": G.r2(F.lam(e, p), *v) if ok else None for k, v in ext.items()}))

if __name__ == "__main__":
    S = sys.argv[1]; path = f"results/grid_gplearn_{S}.jsonl"; K = lambda r: (S, (r["target"], r["noise"]) if S == "classic" else r["case"], r["seed"])
    done = set(map(K, map(json.loads, open(path)))) if os.path.exists(path) else set()
    J = [(S, (n, l), s) for n, l, s in itertools.product(BC.T, BC.LVL, (0, 1, 2))] if S == "classic" else [(S, c, s) for c, s in G.keys(S)]; todo = [j for j in J if j not in done]; assert len(done) + len(todo) == len(J)
    with multiprocessing.get_context("fork").Pool(4, maxtasksperchild=1) as P:
        for r in P.imap_unordered(job, todo): print(r, flush=True)
