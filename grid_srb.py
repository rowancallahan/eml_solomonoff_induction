"""PySR on SRBench, 120 s view. usage: python grid_srb.py run [N] (4 processes, resumable; N = smoke on the first N problems per noise, rows in $SMOKE)
Data, noise, settings and check: srbench.py (branch srbench, m_pysr and solved). expr / exact = PySR's default pick, expr_pick / exact_pick = pysr_pick.py on the stored front."""
import os, sys, json, subprocess, multiprocessing.pool
os.environ["BUDGET"] = "194"  # 120 s x host factor 1.62
import multiprocessing as mp, numpy as np, sympy as sp, srbench as S, pysr_pick as PP
BUDGET, NOISES = 194, (0.0,)  # the 1% level is run by another session

def solved(truth, model):  # from grid_run.py (branch grid-operon-gplearn): a check process that dies counts as unsolved (srbench.py blocks on q.get() for ever)
    q = mp.Queue(); p = mp.Process(target=S.check, args=(truth, model, q)); p.start(); p.join(S.SIMP)
    if p.is_alive(): p.kill(); p.join(); return None, None  # SIGTERM is blocked once Julia is loaded and the child inherits that
    return tuple(q.get()) if p.exitcode == 0 else (None, None)
S.solved = solved  # S.one uses it

def job(name, noise):
    r = S.one("pysr", name, 0, noise); X, y, Xt, yt, ft, truth, s = S.load(name, noise, 0); front = r["info"]["front"]
    loc = {f"x{j + 1}": v for j, v in enumerate(s)} | dict(square=lambda a: a ** 2); parse = lambda q: sp.sympify(q, locals=loc)
    pick = parse(front[PP.pick(X, y, front)]["expr"]); sol, solc = S.solved(truth, pick)
    err = lambda e: float(np.abs(np.asarray(sp.lambdify(s, e, "numpy")(*Xt.T), float) - ft).max() / np.abs(ft).max())
    default = sp.sympify(r["model"], locals={v.name: v for v in s})  # r["model"] is in the data's column names
    return dict(exact=bool(r["solved"]), solved_clean=bool(r["solved_clean"]), simplify_timeout=r["solved"] is None, maxerr=err(default), expr=r["model"], r2_test=r["r2_test"], r2_clean=r["r2_clean"],
                exact_pick=bool(sol), solved_clean_pick=bool(solc), simplify_timeout_pick=sol is None, maxerr_pick=err(pick), expr_pick=str(pick), secs=r["secs"], front=front)

def key(name, noise): return dict(suite=f"srbench{int(noise > 0)}", case=name, seed=0, method="pysr", budget=BUDGET)

def go(j):
    out = subprocess.run(["timeout", str(BUDGET + 4 * S.SIMP + 200), sys.executable, __file__, "job", j[0], str(j[1])], capture_output=True, text=True)
    if out.returncode == 0: return key(*j) | json.loads(out.stdout.strip().splitlines()[-1]) | dict(status="ok")
    status = "timeout" if out.returncode == 124 or "budget exceeded" in out.stderr else "crash"
    return key(*j) | dict(secs=None, exact=False, exact_pick=False, maxerr=None, expr="", expr_pick="", front=[], status=status, error=out.stderr[-500:])

def run(n=None):
    d = os.environ["SMOKE"] if n else "results"; path = lambda s: f"{d}/grid_pysr_{s}.jsonl"
    done = {(r["suite"], r["case"]) for s in ("srbench0", "srbench1") if os.path.exists(path(s)) for r in map(json.loads, open(path(s)))}
    assert len(S.SUBSET) == 54; J = [(m, z) for z in NOISES for m in S.SUBSET[:n] if (key(m, z)["suite"], m) not in done]
    with multiprocessing.pool.ThreadPool(4) as P:
        for r in P.imap_unordered(go, J): open(path(r["suite"]), "a").write(json.dumps(r) + "\n"); print(r["suite"], r["case"], r["status"], r["exact"], r["exact_pick"], r["secs"], flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "job": np.seterr(all="ignore"); print(json.dumps(job(sys.argv[2], float(sys.argv[3]))))
    else: assert sys.argv[1] == "run"; run(*map(int, sys.argv[2:3]))
