"""PySR on grid cells. usage: python grid_pysr.py run|smoke SUITE   (SUITE = new_forms | linreg; 4 workers, resumable)
new_forms: rand_base.pysr / rand_base.score (BUDGET 120 x FACTOR, random_state = cell index, as the rows in results/rand_base.jsonl).
linreg: baselines_fm.m_pysr / lin_coef; exact = the criterion of the v2 rows (true inputs, true product, nothing else).
A worker that dies gives a status row (timeout: SIGALRM after HARD s; else crash) and is restarted."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS"): os.environ[v] = "1"
FACTOR = 1.62  # host speed: rand_like fair_term 109 wall / 20.3 s with 4 workers running (results/grid_host_grid-pysr-a.jsonl)
os.environ["BUDGET"] = str(round(120 * FACTOR))
import json, time, signal, subprocess, itertools, numpy as np
import rand_base as R, new_forms as NF, bench_classic as BC, bench_linreg as BL, baselines_fm as F
BUDGET, HARD, NW = R.BUDGET, 600, 4

def jobs(suite):  # (case, seed, index)
    if suite == "linreg": J = [(g, s, None) for g in BL.REGIMES for s in range(5)]; assert len(J) == 60; return J
    J = [(f"{n}|{l}", s, i) for i, (n, l, s) in enumerate(itertools.product(NF.NEW, BC.LVL, range(3))) if n[:3] not in ("N05", "N06", "N11", "N18", "N26")]; assert len(J) == 210; return J

def lin_exact(e, p, Xt, beta, gamma):
    bh, gh, nl = F.lin_coef(e, p); sc = BL.score(beta, bh, gamma, gh); ft = 1 + Xt @ beta + (0 if gamma is None else gamma[2] * Xt[:, gamma[0]] * Xt[:, gamma[1]])
    ok = sc["tp"] == sc["k"] and sc["fp"] + nl == 0 and (gh is None if gamma is None else bool(sc["interaction"]))
    return bool(ok), float(np.abs(F.lam(e, p)(Xt) - ft).max() / np.abs(ft).max())

def capture():  # the adapters return no loss / complexity: keep the fitted model to read equations_
    from pysr import PySRRegressor; fit = PySRRegressor.fit
    def f(self, *a, **k): global MODEL; MODEL = self; return fit(self, *a, **k)
    PySRRegressor.fit = f
def front():
    F_ = [dict(expr=r.equation, loss=float(r.loss), complexity=int(r.complexity)) for r in MODEL.equations_.itertuples()]; assert F_; return F_

def job(suite, case, seed, i):
    if suite == "new_forms":
        D = R.like(suite, i); assert D["truth"] == case.split("|")[0]; t = time.time(); E = R.pysr(D["X"], D["y"], i); secs = time.time() - t
        Q = [R.score(e, D) for e in E]; return dict(secs=secs, exact=Q[0][0], maxerr=Q[0][1], expr=str(E[0]), front_exact=any(q[0] for q in Q), front=front())
    X, y, Xt, _, beta, gamma = BL.sim(seed=seed, **BL.REGIMES[case]); t = time.time(); e = F.m_pysr(X, y, budget=BUDGET)[0]; secs = time.time() - t
    ok, err = lin_exact(e, X.shape[1], Xt, beta, gamma); return dict(secs=secs, exact=ok, maxerr=err, expr=str(e), front=front())

def row(suite, case, seed, d, status): return json.dumps(dict(suite=suite, case=case, seed=seed, method="pysr", budget=BUDGET) | d | dict(secs=round(d["secs"], 1), status=status) | (dict(form=case.split("|")[0], lvl=float(case.split("|")[1])) if suite == "new_forms" else {}))
def done(out): return {(r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()

def work(suite, out, k, n):
    from pysr import PySRRegressor
    PySRRegressor(niterations=1, parallelism="serial", verbosity=0, progress=False, temp_equation_file=True).fit(np.random.rand(20, 2), np.random.rand(20))  # Julia compile outside the budget
    capture()
    D = done(out)
    for case, seed, i in jobs(suite)[:n][k::NW]:
        if (case, seed) in D: continue
        open(f"{out}.cur{k}", "w").write(json.dumps([case, seed, time.time()])); signal.alarm(HARD); d = job(suite, case, seed, i); signal.alarm(0)
        open(out, "a").write(row(suite, case, seed, d, "ok") + "\n")

def run(suite, out, n):
    cmd = lambda k: subprocess.Popen([sys.executable, __file__, "work", suite, out, str(k), str(n)], stdin=subprocess.DEVNULL)
    P = {k: cmd(k) for k in range(NW)}
    while P:
        time.sleep(5)
        for k, p in list(P.items()):
            if p.poll() is None: continue
            del P[k]
            if p.returncode:
                case, seed, t = json.load(open(f"{out}.cur{k}")); assert (case, seed) not in done(out), f"worker {k} died outside a job"
                open(out, "a").write(row(suite, case, seed, dict(secs=time.time() - t, exact=False, maxerr=None, expr="", front=[]), "timeout" if p.returncode == -signal.SIGALRM else "crash") + "\n"); P[k] = cmd(k)
    assert len(done(out)) == len(jobs(suite)[:n])
    for k in range(NW):
        if os.path.exists(f"{out}.cur{k}"): os.remove(f"{out}.cur{k}")

if __name__ == "__main__":
    np.seterr(all="ignore"); mode, suite = sys.argv[1:3]
    if mode == "work": work(suite, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif mode == "smoke": run(suite, f"{os.environ['SMOKE']}/smoke_{suite}.jsonl", 2)
    else: assert mode == "run"; run(suite, f"results/grid_pysr_{suite}.jsonl", 10 ** 6)
