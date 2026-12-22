"""Missing grid cells: Operon / gplearn, adapters and exact checks of the existing suites.
usage: python grid_run.py PACKAGE SUITE   (4 processes, resumable) -> results/grid_PACKAGE_SUITE.jsonl
Fit cap: BUDGET s wall (SIGALRM kill at BUDGET + 10); 1 thread. srbench: srbench.one (its own BUDGET + 5 cap)."""
import os, sys, json, signal, subprocess, time, itertools, multiprocessing.pool
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
SKIP = ("N05", "N06", "N11", "N18", "N26"); SIZE = dict(poisson=48, new_forms=210, fair_term=120, random=102, srbench0=54, srbench1=54)

def jobs(suite):  # (case, seed, index): index = rand_like cell index (= the Operon seed of the existing rows)
    if suite == "poisson":
        import bench_poisson as BP; J = [(f"{n}|{N}", s, 0) for n in BP.T for N in (100, 1000) for s in range(3)]
    elif suite == "new_forms":
        import new_forms as NF, bench_classic as BC; J = [(f"{n}|{l}", s, i) for i, (n, l, s) in enumerate(itertools.product(NF.NEW, BC.LVL, (0, 1, 2))) if n[:3] not in SKIP]
    elif suite == "fair_term":
        import bench_classic as BC; J = [(n, s, i) for i, (n, s) in enumerate(itertools.product(BC.T, (0, 1, 2)))]
    elif suite == "random":
        import rand_base as B; J = [(r["suite"], r["seed"], 0) for r in B.subset()]
    else:
        import srbench as S; J = [(n, 0, 0) for n in S.SUBSET]
    assert len(J) == SIZE[suite] and len(set(j[:2] for j in J)) == len(J) and all(j[1] < 900_000 for j in J), (suite, len(J))
    return J

def data(suite, case, seed, i):  # -> dict for rand_base.score (poisson: ft = noiseless mean on the test set)
    import rand_base as B, bench_rand as BR
    if suite == "poisson":
        import bl_grid as G; X, y, Xc, fc, *_ = G.data(suite, case, seed); return dict(X=X, y=y, Xt=Xc, ft=fc)
    if suite == "random": return (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed)
    return B.like(suite, i)

def check(suite, D, e):  # -> exact, maxerr
    import rand_base as B
    strict, err, n = B.score(e, D)
    if suite == "poisson":
        import bl_grid as G; return G.exact(e, D["Xt"], D["ft"], 1e-6), err
    return bool(strict and n <= B.nroots(D)), err

def one(pkg, suite, case, seed, i):
    import rand_base as B, bl_grid as G, numpy as np; np.seterr(all="ignore")
    D = data(suite, case, seed, i); signal.alarm(int(os.environ["BUDGET"]) + 10); t = time.time()
    e = B.operon(D["X"], D["y"], i if suite in ("new_forms", "fair_term") else seed)[0] if pkg == "operon" else G.m_gplearn(D["X"], D["y"])[0]
    secs = round(time.time() - t, 1); signal.alarm(0); out = dict(secs=secs, expr=str(e)[:2000], status="ok" if e.free_symbols else "empty")
    print(json.dumps(out), flush=True)  # kept if the check below fails
    ok, err = check(suite, D, e); print(json.dumps(out | dict(exact=ok and out["status"] == "ok", maxerr=err)))

def go(job):
    pkg, suite, case, seed, i = job; budget = int(os.environ["BUDGET"]); srb = suite.startswith("srbench")
    cmd = [sys.executable, "srbench.py", "one", pkg, case, str(seed), "0" if suite == "srbench0" else "0.01"] if srb else [sys.executable, "grid_run.py", "one", pkg, suite, case, str(seed), str(i)]
    p = subprocess.run(["timeout", str(budget + 400), *cmd], capture_output=True, text=True); lines = p.stdout.strip().splitlines()
    row = dict(suite=suite, case=case, seed=seed, method=pkg, budget=budget, secs=None, exact=False, maxerr=None, expr="", status="ok")
    if srb and p.returncode == 0:
        r = json.loads(lines[-1]); row |= dict(secs=r["secs"], exact=bool(r["solved"]), expr=r["model"][:2000], status="ok" if any(v in r["model"] for v in ("X", "x")) else "empty", solved_clean=bool(r["solved_clean"]), check_timeout=r["solved"] is None, r2_test=r["r2_test"])
    elif lines: row |= json.loads(lines[-1])
    if p.returncode:
        timeout = p.returncode in (-signal.SIGALRM, 128 + signal.SIGALRM, 124) or "budget exceeded" in p.stderr
        row["status"] = ("score_timeout" if lines else "timeout") if timeout else ("score_crash" if lines else "crash")
        if row["secs"] is None: row["secs"] = budget + 10
        if not timeout: row["err"] = p.stderr[-300:]
    return row

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])); sys.exit()
    pkg, suite = sys.argv[1:3]; assert pkg in ("operon", "gplearn") and suite in SIZE
    os.environ["BUDGET"] = "600" if suite.startswith("srbench") else "120"
    path = f"results/grid_{pkg}_{suite}.jsonl"
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    todo = [(pkg, suite, *j) for j in jobs(suite) if j[:2] not in done][:int(os.environ.get("LIMIT", 10 ** 6))]
    with multiprocessing.pool.ThreadPool(4) as P, open(path, "a") as f:
        for r in P.imap_unordered(go, todo): print(json.dumps(r), file=f, flush=True)
