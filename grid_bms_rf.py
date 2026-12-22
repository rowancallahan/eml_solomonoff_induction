"""BMS (rand_base.bms, rand_base.score) on the grid cells, 120 s x host factor per fit, 1 thread, 4 processes. BMS_DIR = clone of rguimera/machine-scientist.
usage: python grid_bms_rf.py run fair_term|random [N]  (resumable: keys in results/grid_bms_SUITE.jsonl are skipped; N = first N cases only)
       python grid_bms_rf.py truth  (the exact check accepts a known truth and rejects it without the linear term)"""
import os
import json
BUDGET = round(120 * json.loads(open(os.environ.get("HOST_FILE", "results/grid_host_grid-bms-b.jsonl")).read())["factor"]); os.environ["BUDGET"] = str(BUDGET)  # read by rand_base at import; 120 s x host factor
import sys, json, time, itertools, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, sympy as sp
import rand_base as R, bench_rand as BR, bench_classic as BC

def cases(suite):  # (case, seed, seed handed to BMS)
    if suite == "fair_term": return [(n, s, i) for i, (n, s) in enumerate(itertools.product(BC.T, (0, 1, 2)))]  # BMS seed = cell index, as rand_base on a cell
    assert suite == "random"; S = [(r["suite"], r["seed"], r["seed"]) for r in R.subset()]; assert len(S) == 102; return S

def data(suite, case, seed, idx):
    if suite == "fair_term": D = R.like("fair_term", idx); assert D["terms"][0] == case; return D
    r = next(r for r in R.subset() if (r["suite"], r["seed"]) == (case, seed)); D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); assert D["truth"] == r.get("truth", D["truth"]); return D

def one(suite, i):  # child process: one row on the last stdout line
    case, seed, idx = cases(suite)[i]; D = data(suite, case, seed, idx); assert seed < 900_000; np.seterr(all="ignore")
    t = time.time(); e, = R.bms(D["X"], D["y"], idx); secs = time.time() - t; strict, maxerr, n = R.score(e, D)
    print(json.dumps(dict(exact=bool(strict and n <= R.nroots(D)), secs=round(secs, 1), maxerr=maxerr, expr=str(e), status="ok" if e.free_symbols else "empty", bms_raw=R.bms.raw)))  # full equation: BMS string + parameter values

def job(suite, i):
    case, seed, _ = cases(suite)[i]; t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(BUDGET + 280), sys.executable, __file__, "one", suite, str(i)], capture_output=True, text=True)  # 120 s sampling + import / scoring slack
    if p.returncode == 0: out = json.loads(p.stdout.splitlines()[-1])
    else: out = dict(exact=False, secs=round(time.time() - t, 1), maxerr=None, expr="", status="timeout" if p.returncode in (-9, 124, 137) else "crash"); print(case, seed, p.returncode, p.stderr[-2000:], file=sys.stderr, flush=True)
    return dict(suite=suite, case=case, seed=seed, method="bms", budget=BUDGET, **out)

def run(suite, n=None):
    assert os.path.isdir(os.environ["BMS_DIR"]); f = f"results/grid_bms_{suite}.jsonl"; key = lambda r: (r["suite"], r["case"], r["seed"], r["method"])
    done = {key(json.loads(l)) for l in open(f)} if os.path.exists(f) else set()
    todo = [i for i, (c, s, _) in enumerate(cases(suite)) if (suite, c, s, "bms") not in done and (n is None or i < int(n))]
    with ThreadPoolExecutor(4) as pool, open(f, "a") as out:
        for fu in as_completed([pool.submit(job, suite, i) for i in todo]): r = fu.result(); out.write(json.dumps(r) + "\n"); out.flush(); print(r["case"], r["seed"], r["exact"], r["secs"], r["status"], flush=True)

def truth():
    x1, x2, x3 = sp.symbols("x1 x2 x3", positive=True); F = sp.Float
    for suite, c, s in (("fair_term", BC.T and list(BC.T)[0], 0), ("random", "rand_classic", 50000)):
        D = data(suite, c, s, 0); good = F(1.3) * x1 * x2 / x3 ** 2 + F(1.7) * x1 + (F(2.) if suite == "random" else 0)
        a, b = R.score(good, D), R.score(F(1.3) * x1 * x2 / x3 ** 2 + F(2.), D); print(suite, D["truth"], a, b); assert a[0] and not b[0]

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
