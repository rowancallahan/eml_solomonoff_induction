"""PySR on SRBench at 1% noise (54 problems, seed 0), 120 reference-host seconds per fit. usage: python grid_pysr_srbench1.py smoke | run  (4 workers, resumable) -> results/grid_pysr_srbench1.jsonl
Data, noise, settings and check: srbench.py (branch srbench: load, m_pysr, solved), unchanged. exact / expr = PySR's default pick, exact_pick / expr_pick = pysr_pick.py on the stored front.
Workers, warm-up and host-factor calibration (start and hourly) as in grid_pysr_classic.py."""
import grid_pysr_classic as G  # first: sets the 1-thread variables
import os, sys, json, time, multiprocessing as mp, numpy as np, sympy as sp, srbench as S, pysr_pick as PP
from concurrent.futures import ProcessPoolExecutor
PATH, BUDGET = "results/grid_pysr_srbench1.jsonl", 120

def warm():  # also compiles m_pysr's own path
    G.warm(); X = np.random.default_rng(0).uniform(1, 2, (750, 3)); S.BUDGET = 20; S.m_pysr(X, X[:, 0] * np.sin(X[:, 1]) + X[:, 2], sp.symbols("a b c"))

def solved(truth, model, limit=S.SIMP):  # srbench.solved (wrapper of grid_run.py, branch grid-operon-gplearn): a check process that dies counts as unsolved instead of blocking q.get();
    q = mp.Queue(); p = mp.Process(target=S.check, args=(truth, model, q)); p.start(); p.join(limit)  # kill, not terminate: SIGTERM is blocked in children of a Julia process
    if p.is_alive(): p.kill(); p.join(); return None, None
    return tuple(q.get()) if p.exitcode == 0 else (None, None)

def checktest():  # in a warmed worker: a timeout and a crash both return and leave no process behind
    x = sp.Symbol("x"); assert solved(x, x) == (True, True) and solved(x, x, .01) == (None, None) and solved(x, "(", 30) == (None, None) and not mp.active_children(); return "ok"

def fit(name, F, budget=BUDGET):
    np.seterr(all="ignore"); X, y, Xt, yt, ft, truth, s = S.load(name, .01, 0); S.BUDGET = budget * F; S.INFO.clear()
    t = time.time(); model, pred = S.m_pysr(X, y, s); raw = time.time() - t; front = S.INFO["front"]
    loc = {f"x{j + 1}": v for j, v in enumerate(s)} | dict(square=lambda a: a ** 2); pick = sp.sympify(front[PP.pick(X, y, front)]["expr"], locals=loc)
    def err(mu): e = float(np.abs(np.asarray(mu, float) - ft).max() / np.abs(ft).max()); return e if np.isfinite(e) else None
    sol, solc = solved(truth, model); psol, psolc = solved(truth, pick); mu = np.nan_to_num(np.asarray(pred(Xt), float), nan=0, posinf=0, neginf=0)
    return dict(suite="srbench1", case=name, seed=0, method="pysr", budget=budget, secs_raw=round(raw, 1), host_factor=round(F, 3), secs=round(raw / F, 1), status="ok",
                exact=bool(sol), solved_clean=bool(solc), simplify_timeout=sol is None, maxerr=err(mu), expr=str(model), r2_test=S.r2(yt, mu), r2_clean=S.r2(ft, mu),
                exact_pick=bool(psol), solved_clean_pick=bool(psolc), simplify_timeout_pick=psol is None, maxerr_pick=err(sp.lambdify(s, pick, "numpy")(*Xt.T) * np.ones(len(ft))), expr_pick=str(pick), truth=str(truth), front=front)

def run(smoke=False):
    assert len(S.SUBSET) == 54
    done = {r["case"] for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else set(); todo = [n for n in S.SUBSET if n not in done]; print("todo", len(todo), flush=True)
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=warm) as P:
        assert P.submit(checktest).result() == "ok"
        if smoke: r = P.submit(fit, todo[0], 1.5, 20).result(); print({k: v for k, v in r.items() if k != "front"}, len(r["front"])); return
        b = [P.submit(G.busy, 90) for _ in range(3)]; F = P.submit(G.cal).result(); [a.result() for a in b]
        last, live, c = time.time(), [], None; print("host factor", round(F, 3), time.ctime(), flush=True)
        with open(PATH, "a") as f:
            while todo or live:
                while len(live) + bool(c) < 4 and todo:
                    if time.time() - last > 3600 and c is None: c = P.submit(G.cal); last = time.time()
                    else: live.append(P.submit(fit, todo.pop(0), F))
                time.sleep(1)
                if c and c.done(): F, c = c.result(), None; print("host factor", round(F, 3), time.ctime(), flush=True)
                for a in [a for a in live if a.done()]: f.write(json.dumps(a.result(), default=lambda o: o.item()) + "\n"); f.flush(); live.remove(a)
    print("finished", time.ctime())

if __name__ == "__main__": run(dict(smoke=True, run=False)[sys.argv[1]])
