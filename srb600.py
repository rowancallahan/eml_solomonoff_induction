"""SRBench-54 at 1% noise, one seed, 600 reference-host seconds, 8 GB, one thread; code = this checkout (speed 0de6748). usage: python srb600.py OUT.jsonl   (4 processes, resumable)
Host factor as grid_v2.py (grid-mae): four fair_term runs with known reference times, factor = median(now / REF); budget = 600 * factor raw seconds, secs = raw / factor.  [copy of branch noise: needs its noise_bench.py; changed here: code f258d6a, 92% of the budget, max_gb 3, F = host factor from the environment]
Row: strict (SRBench check, constants rounded to 3 decimals), struct (MAP structure, every coefficient refit free, matches the noiseless test target to 1e-6: bench_unified.check),
mse_clean / mse_noisy (test, relative to the variance of the target), equation, key."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
B, REF, CAL = 600, {104: 35.0, 109: 20.3, 111: 24.4, 112: 20.7}, os.environ.get("CAL_DIR", "../cal")
def one(name, F):
    import sympy as sp, noise_bench as NB, bench_unified as U, bench_suites as BS
    X, y, Xt, yt, ft, truth, s = NB.load(name, .01); t = time.time(); _, d = U.fit(X, y, "normal", budget=.92 * B * float(F), max_gb=3); secs = time.time() - t; st = d["st"]; mu = U.pred(st, Xt)
    eq = BS.equation(st, X.shape[1]); model = sp.sympify(eq, locals={f"x{j + 1}": v for j, v in enumerate(s)}); rel = lambda a: float(np.mean((a - mu) ** 2) / np.var(a))
    U.emit(dict(secs_raw=round(secs, 1), strict=NB.solved(truth, model), struct=bool(U.check(d, Xt, ft, 1e-6)[0]), mse_clean=rel(ft), mse_noisy=rel(yt), r2_clean=1 - rel(ft), equation=str(model), truth=str(truth), key=U.key(st), p=len(s), rule_noise=d["noise"], status="ok"))
def cal(i): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], capture_output=True, check=True, cwd=CAL); return (time.time() - t) / REF[i]
def go(a):
    name, F = a; t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 8388608; exec timeout {int(B * F * 1.25 + 120)} "$@"', "_", sys.executable, "srb600.py", "one", name, str(F)], capture_output=True, text=True)
    r = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(secs_raw=round(time.time() - t, 1), strict=False, struct=False, status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr else "crash: " + p.stderr[-300:])
    return dict(problem=name, noise=.01, seed=0, method="v2", budget=B, code="f258d6a") | r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=round(F, 2))
if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3]); sys.exit()
    path = sys.argv[1]; done = {json.loads(l)["problem"] for l in open(path)} if os.path.exists(path) else set(); N = open("data/srbench_names.txt").read().split(); sub = [n for n in N if n.startswith("feynman")][::3] + [n for n in N if n.startswith("strogatz")]; assert len(sub) == 54; names = [n for n in sub if n not in done]  # the srbench runner's subset
    with ThreadPool(4) as P, open(path, "a") as f:
        F = float(os.environ["F"]); print("host factor", round(F, 2), len(names), "to run", flush=True)
        for r in P.imap_unordered(go, [(n, F) for n in names]): f.write(json.dumps(r) + "\n"); f.flush()
