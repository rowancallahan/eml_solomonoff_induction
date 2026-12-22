"""BMS cells of the benchmark grid. usage: BMS_DIR=... python grid_bms.py nguyen|new_forms [N]   (4 processes, resumable, N = only the first N missing)
Fit and settings: rand_base.bms, 120 s x host factor (results/grid_host_grid-bms-b.jsonl); *_raw120 = unscaled 120 s.  nguyen: data and check of run_paper.py (origin/paper-benchmarks): 1% noise, max |model - f| < 1e-2 max|f| on 1000 points of the box.
new_forms: rand_like cell, rand_base.score (strict), BMS seed = cell index, as rand_base.py does for a cell.  Sympy symbols are real instead of positive if an input is negative."""
import os, sys, json, time, itertools, subprocess
BUDGET = round(120 * json.loads(open("results/grid_host_grid-bms-b.jsonl").read())["factor"]); os.environ["BUDGET"] = str(BUDGET)  # 120 s scaled by the host factor
import numpy as np, sympy as sp
import rand_base as RB
SKIP = ("N05", "N06", "N11", "N18", "N26")
def keys(suite):
    if suite == "nguyen": return {(f"nguyen{k}", s): None for k in range(1, 13) for s in (0, 1, 2)}
    import rand_like as L, new_forms as NF
    K = {(f"{n}|{l}", s): i for i, (n, l, s) in enumerate(itertools.product(NF.NEW, L.BC.LVL, (0, 1, 2))) if n[:3] not in SKIP}
    assert len(K) == 210; return K
def nguyen_data(case, seed):
    import data_papers as D
    X, y0, t = D.gen(case); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0))
    Xg = np.random.default_rng(1).uniform(X.min(0), X.max(0), (1000, X.shape[1])); xs = sp.symbols(f"x0:{X.shape[1]}")
    return X, y, Xg, sp.lambdify(xs, sp.sympify(t, locals=dict(zip(map(str, xs), xs))), "numpy")(*Xg.T)
def nguyen_check(e, Xg, fg):
    p = np.asarray(sp.lambdify(RB.SYM(Xg.shape[1]), e, ["scipy", "numpy"])(*Xg.T)) * np.ones(len(fg))
    err = float(np.abs(p - fg).max() / np.abs(fg).max()); return err < 1e-2, err
def symbols_for(X):
    if X.min() < 0: RB.SYM = lambda p: sp.symbols([f"x{j + 1}" for j in range(p)], real=True)
def one(suite, case, seed):
    np.seterr(all="ignore")
    if suite == "nguyen": X, y, Xg, fg = nguyen_data(case, seed); s = seed
    else: s = keys(suite)[case, seed]; D = RB.like("new_forms", s); X, y = D["X"], D["y"]; assert case == f"{D['terms'][0]}|{[.01, .05][s // 3 % 2]}" and seed == s % 3
    symbols_for(X); t = time.time(); e = RB.bms(X, y, s)[0]; secs = time.time() - t
    if suite == "nguyen": ok, err = nguyen_check(e, Xg, fg)
    else: ok, err, _ = RB.score(e, D)
    print(json.dumps(dict(secs=round(secs, 1), exact=bool(ok), maxerr=err if err is not None and np.isfinite(err) else None, expr=str(e)[:400], status="ok" if e.free_symbols else "constant")))
def run(suite, n=None):
    from multiprocessing.pool import ThreadPool
    assert os.path.isdir(os.environ["BMS_DIR"]); out = f"results/grid_bms_{suite}.jsonl"
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    def job(k):
        t = time.time(); r = subprocess.run(["timeout", str(BUDGET + 120), sys.executable, __file__, "one", suite, k[0], str(k[1])], capture_output=True, text=True)
        if r.returncode == 0: res = json.loads(r.stdout.strip().splitlines()[-1])
        else: res = dict(secs=round(time.time() - t, 1), exact=False, maxerr=None, expr="", status="timeout" if r.returncode == 124 else "crash: " + r.stderr.strip()[-200:])
        return dict(suite=suite, case=k[0], seed=k[1], method="bms", budget=BUDGET) | res
    with ThreadPool(4) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(job, [k for k in keys(suite) if k not in done][:n]): f.write(json.dumps(r) + "\n"); f.flush()
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one": one(a[1], a[2], int(a[3]))
    else: run(a[0], int(a[1]) if len(a) > 1 else None)
