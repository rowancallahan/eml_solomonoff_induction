"""PySR on the core_poly sets 720108..720215. usage: python grid_core.py run [FIRST N OUT] (4 fits in parallel, resumable)
core_poly.py (branch core-poly) unchanged: data, rand_base.pysr at 120 s x host factor, one() for mae / mse / exact. Added: the front, and *_pick columns for pysr_pick.py on it."""
import os, sys, json, time, subprocess
os.environ["HOST_FACTOR"] = "1.62"
import core_poly as C, pysr_pick as PP, numpy as np, sympy as sp
from multiprocessing.pool import ThreadPool
F = float(os.environ["HOST_FACTOR"]); B = 120 * F
PICK = ("exact", "maxerr", "mae_in", "mae_ex", "mse_in", "mse_ex", "expr", "n_terms", "checked")

def one(seed):
    from pysr import PySRRegressor
    PySRRegressor(niterations=1, parallelism="serial", verbosity=0, progress=False, temp_equation_file=True).fit(np.random.rand(20, 2), np.random.rand(20))  # Julia compile outside the budget
    fit = PySRRegressor.fit
    def keep(self, *a, **k): global MODEL; MODEL = self; return fit(self, *a, **k)
    PySRRegressor.fit = keep
    D = C.data(seed); f, e, ex = C.pysr(D, B); front = [dict(expr=r.equation, loss=float(r.loss), complexity=int(r.complexity)) for r in MODEL.equations_.itertuples()]
    xs = C.symbols(D["X"]); pick = sp.sympify(front[PP.pick(D["X"], D["y"], front)]["expr"], locals={f"x{j + 1}": v for j, v in enumerate(xs)} | dict(square=lambda a: a ** 2))
    C.pysr = lambda D, B: (f, e, ex | dict(front=front)); C.one("pysr", seed, B); print("PICK", flush=True)
    C.pysr = lambda D, B: (C.lam(pick, xs), pick, dict(secs=ex["secs"])); C.one("pysr", seed, B)

def job(seed):
    t = time.time(); cap = 120 * F
    p = subprocess.run(["bash", "-c", 'ulimit -v 16000000; exec timeout -s KILL {} "$@"'.format(round(cap + 60 * F + 300)), "_", sys.executable, "grid_core.py", "one", str(seed)], capture_output=True, text=True); wall = time.time() - t
    parts = p.stdout.split("PICK\n"); L, P = [[json.loads(l[4:]) for l in s.splitlines() if l[:4] == "ROW "] for s in (parts + [""])[:2]]
    fail = lambda rows: ("ok" if rows[-1].get("checked") else "check_timeout") if rows else "timeout" if p.returncode in (-9, 137) else "crash: " + p.stderr[-300:]
    base = dict(exact=False, mae_in=1., mae_ex=1., mse_in=1., mse_ex=1., expr="")
    row = dict(method="pysr", **C.data(seed)["meta"], **base, secs=wall, front=[]) | (L[-1] if L else {}); q = base | (P[-1] if P else {})
    row |= {f"{k}_pick": q[k] for k in PICK if k in q} | dict(status=fail(L), status_pick=fail(P))
    if row["secs"] > cap * 1.15 + 5: row |= dict(late=True)
    return row | dict(host=F, secs=round(row["secs"] / F, 1), secs_raw=round(row["secs"], 1))

def run(first=720108, n=108, out="results/core_poly_pysr.jsonl"):
    done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set()
    with ThreadPool(4) as P, open(out, "a") as f:
        for r in P.imap_unordered(job, [s for s in range(int(first), int(first) + int(n)) if s not in done]): f.write(json.dumps(r) + "\n"); f.flush()
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2]))
    else: assert sys.argv[1] == "run"; run(*sys.argv[2:])
