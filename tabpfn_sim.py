"""TabPFN (v2 weights, one fit per run, 1 thread) on simulated suites, same data and held-out points as grid_mae.py. usage: python tabpfn_sim.py run [SUITE ..]  (4 processes, resumable) -> results/tabpfn_sim.jsonl, merged by grid_mae.py
Runs: seed 0 of new_forms, fair_term, classic and linreg; all 102 random draws (their seed is the draw, not a repeat). Time = fit + predict, cap 600 reference-host seconds (factor as in real_grid.py); over the cap or out of memory = failed, score 1. No equation, so no exact recovery."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, itertools, collections, numpy as np
from multiprocessing.pool import ThreadPool
OUT, SUITES = "results/tabpfn_sim.jsonl", ("new_forms", "fair_term", "classic", "random", "linreg")
def jobs(s):
    import grid_mae as M, bench_linreg as BL
    J = [(r["suite"], r["seed"]) for r in M.RB.subset()] if s == "random" else [(c, 0) for c in BL.REGIMES] if s == "linreg" else [(c, k) for c, k in M.CELL[s] if k == 0]; assert len(J) == dict(new_forms=70, fair_term=40, classic=80, random=102, linreg=12)[s]; return J
def one(s, c, k):
    import grid_mae as M, real_grid as RG; X, y, pts = M.data(s, c, int(k)); med = np.median(y); t = time.time(); f = RG.tabpfn(X, y, 0)[0]; q = f(np.r_[pts[0][0], pts[1][0]]); P = np.split(q, [len(pts[0][0])]); o = dict(secs_raw=round(time.time() - t, 1), status="ok")
    for n, p, (_, g) in zip(("in", "ex"), P, pts): assert np.isfinite(p).all(); o |= {"in_" if n == "in" else n: float(np.abs(p - g).mean() / np.abs(g - med).mean()), "mae_" + n: float(np.abs(p - g).mean()), "mse_" + n: float(((p - g) ** 2).mean() / ((med - g) ** 2).mean())}
    print("\n" + json.dumps(o))
def go(a):
    s, c, k, F = a; t = time.time(); p = subprocess.run(["timeout", str(round(600 * F)), sys.executable, "tabpfn_sim.py", "one", s, c, str(k)], capture_output=True, text=True); r = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else dict(secs_raw=round(time.time() - t, 1), status="timeout" if p.returncode == 124 else "oom" if p.returncode in (-9, 137) or "memory" in p.stderr.lower() else "crash", err=p.stderr[-300:], in_=1., ex=1., mae_in=None, mae_ex=None, mse_in=1., mse_ex=1.)
    return dict(suite=s, case=c, seed=k, method="tabpfn", budget=600, host_factor=round(F, 3), secs=round(r["secs_raw"] / F, 1)) | r
def run(*S):
    import real_grid as RG, grid_v2 as V; done = {(r["suite"], r["case"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); J = [(s, *j) for s in S or SUITES for j in jobs(s)]
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(OUT, "a") as f:
        F = float(os.environ.get("FACTOR") or np.median(P.map(RG.cal, V.REF, chunksize=1))); print("host factor", F, flush=True)
        import grid_mae as M; D = {j: M.data(*j)[0].shape for j in J}; C = collections.defaultdict(list); [C[D[j]].append(j) for j in J if j[0] == "random"]; half = {j for d, c in C.items() if d[0] * d[1] >= 10000 for j in c[1::2]}  # total time over 3 h: every second random draw per (rows, inputs) class from 10,000 cells on is left out
        J = sorted((j for j in J if j not in done | half), key=lambda j: np.prod(D[j])); print(len(half - done), "left out", len(J), "to do", flush=True)  # smallest training sets first: the largest hit the time cap
        for r in P.imap_unordered(go, [(*j, F) for j in J]): f.write(json.dumps(r) + "\n"); f.flush(); print(r["suite"], r["case"], r["secs"], r["status"], r.get("err", "")[-200:], flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
