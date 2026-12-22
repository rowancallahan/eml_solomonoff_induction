"""v2 rows of the benchmark grid. usage: python grid_v2.py SUITE   (one process per run, 4 in parallel, resumable) -> results/grid_v2_SUITE.jsonl
Cap 300 s wall / 4.5 GB per process.  secs = time in the fits only, start-up excluded as in the other grid rows (both noise fits where the domain rule needs them), so exact and secs <= 120 is the 120 s count.
Data, noise family, tolerance as in bench_unified / bench_suites / bench_fast / bench_poisson; exact = domain rule MAP, bench_unified.check.
Host speed: the container moved to a slower host during the work.  Before each suite four fair_term runs with known wall times on the first host (REF, where the PySR / Operon and the earlier v2 rows ran) are repeated, 4 in parallel;
factor = median(time now / REF).  The cap is 300 * factor raw seconds; secs = raw / factor (first-host seconds), secs_raw and host_factor are kept in each row.
linreg: exactly the true inputs and product (bench_unified.linreg).  nguyen: data and check of run_paper.py: max |MAP - f| < 1% of max |f| on 1000 points of the box, no refit."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, itertools, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
CAP, REF, AF = 300, {104: 35.0, 109: 20.3, 111: 24.4, 112: 20.7}, ("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "gravity", "single-exp"); C = lambda *a: list(itertools.product(*a))
def jobs(s):
    import bench_classic as BC, bench_wide as BW, bench_odd as BO, bench_linreg as BL, bench_poisson as BP
    J = dict(classic=[(f"{n}|{l}", k) for n, l, k in C(BC.T, BC.LVL, range(3))], wide=[(f"{n}|{z}", k) for n, z, k in C(BW.T, ("rel", "abs"), range(3))], autofe=C(AF, range(3)), odd=C(BO.TRUTHS, range(2)), linreg=C(BL.REGIMES, range(5)),
             poisson=[(f"{n}|{N}", k) for n, N, k in C(BP.T, (100, 1000), range(3))], nguyen=C([f"nguyen{k}" for k in range(1, 13)], range(3)))[s]
    assert len(J) == dict(classic=240, wide=108, autofe=21, odd=16, linreg=60, poisson=48, nguyen=36)[s]; return J
def data(s, c, k):  # -> X, y, noise, check points, noiseless f there, tolerance
    if s == "classic": import bench_classic as BC; n, l = c.split("|"); X, y, Xg, fg = BC.data(n, float(l), k); return X, y, "normal", Xg, fg, 1e-6
    if s == "wide": import bench_wide as BW; n, z = c.split("|"); X, y, Xg, fg = BW.data(n, z, k); return X, y, "lognormal" if z == "rel" and y.min() > 0 else "normal", Xg, fg, 1e-8
    if s == "autofe": import bench_autofe as BA; X, y, Xt, ft, _, fam, _ = BA.sim(c, 5, 1000, 10, k); return X, y, "lognormal" if fam == "lognormal" else "normal", Xt, ft, 1e-6
    if s == "odd": import bench_odd as BO; D = BO.sim(c, k); return D["X"], D["y"], "normal", D["Xg"], D["fg"], 1e-6
    if s == "poisson": import bench_poisson as BP; n, N = c.split("|"); X, y, Xt, _, mu = BP.sim(n, int(N), k); return X, y, "poisson", Xt, mu, 1e-6
    import data_papers as D, sympy as sp; X, y0, t = D.gen(c); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(k).standard_normal(len(y0)); xs = sp.symbols(f"x0:{X.shape[1]}")
    Xg = np.random.default_rng(1).uniform(X.min(0), X.max(0), (1000, X.shape[1])); return X, y, "normal", Xg, sp.lambdify(xs, sp.sympify(t, locals=dict(zip(map(str, xs), xs))), "numpy")(*Xg.T), 1e-2
def one(s, c, k):
    import bench_unified as U, bench_suites as BS
    if s == "linreg":
        import bench_linreg as BL, graph_eml as G; X, y, Xt, _, beta, gamma = BL.sim(seed=k, **BL.REGIMES[c]); t = time.time(); st = U.fit1(X, y, "normal", chains=2, seed=k)["st"]; secs = time.time() - t
        want = [("x", int(j)) for j in np.flatnonzero(beta)] + ([] if gamma is None else [G.canon(("mul", ("x", int(gamma[0])), ("x", int(gamma[1]))))]); ok = st.top == 0 and sorted(map(repr, st.trees)) == sorted(map(repr, want))
        ft = 1 + Xt @ beta + (0 if gamma is None else gamma[2] * Xt[:, gamma[0]] * Xt[:, gamma[1]]); err = np.abs(U.pred(st, Xt) - ft).max() / np.abs(ft).max(); nz = "normal"
    else:
        X, y, noise, Xg, fg, tol = data(s, c, k); t = time.time(); _, r = U.fit(X, y, noise, seed=k); secs = time.time() - t; st, nz = r["st"], r["noise"]
        if s == "nguyen": err = np.abs(U.pred(st, Xg) - fg).max() / np.abs(fg).max(); ok = err < tol
        else: ok, info = U.check(r, Xg, fg, tol); err = info["maxerr"] if info else None
    U.emit(dict(secs=round(secs, 1), exact=bool(ok), maxerr=None if err is None or not np.isfinite(err) else float(err), expr=BS.equation(st, X.shape[1])[:400], status="ok", key=U.key(st)[:400], rule_noise=nz))
def cal(i): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], capture_output=True, check=True); return (time.time() - t) / REF[i]
def go(a):
    s, c, k, F = a; t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 4500000; exec timeout {CAP * F} "$@"', "_", sys.executable, "grid_v2.py", "one", s, c, str(k)], capture_output=True, text=True)
    res = json.loads(p.stdout) if p.returncode == 0 else dict(secs=round(time.time() - t, 1), exact=False, maxerr=None, expr="", status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr else "crash: " + p.stderr[-200:])
    return dict(suite=s, case=c, seed=k, method="v2", budget=CAP) | res | dict(secs=round(res["secs"] / F, 1), secs_raw=res["secs"], host_factor=round(F, 2), code="7f6ec0d")
if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()
    s = sys.argv[1]; path = f"results/grid_v2_{s}.jsonl"; done = {(r["case"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    with ThreadPool(4) as P, open(path, "a") as f:
        F = float(np.median(P.map(cal, REF, chunksize=1))); print(s, "host factor", round(F, 2), flush=True)
        for r in P.imap_unordered(go, [(s, *j, F) for j in jobs(s) if j not in done][:int(os.environ.get("LIMIT", 10 ** 6))]): f.write(json.dumps(r) + "\n"); f.flush()
