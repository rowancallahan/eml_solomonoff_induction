"""Breadth benchmark runner. usage: python breadth_run.py METHOD SECONDS   -> results/breadth_METHOD_SECONDS.jsonl (4 processes, resumable; LIMIT=n for a test)
       python breadth_run.py express                                       -> results/breadth_express.jsonl (can our grammar write each truth? the truth graph refit to the noiseless f, no search)
METHOD: v2 (not told the noise family: bench_unified.fit's own choice), v2_told (side column: told normal / poisson / lognormal), and the baselines of breadth_base.py (pysr, pysr_pois, operon, bms).
SECONDS are reference-host seconds: factor = median(now / REF) over four fair_term runs (as grid_v2.py; needs a grid-mae checkout in CAL_DIR, default ../cal; or HOST_FACTOR=f). 8 GB, one thread.
Row: expr (full fitted equation in x1..xp, sympy text), strict (v2 only: bench_unified.check, 1e-6), rse / rae in range and in extrapolation (squared error / variance of f, absolute error / mean |f - mean f|), length (nodes of expr).
The grades right / nearly / right_form come later from the stored expr by the rule of audit/audit_cells.py (grid-audit 014e45d)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import breadth_eqs as E
REF, CAL = {104: 35.0, 109: 20.3, 111: 24.4, 112: 20.7}, os.environ.get("CAL_DIR", "../cal")
def err(mu, f): mu = np.asarray(mu, float); ok = np.isfinite(mu).all(); return (float(np.mean((mu - f) ** 2) / np.var(f)), float(np.mean(np.abs(mu - f)) / np.mean(np.abs(f - f.mean())))) if ok else (None, None)
def measures(expr, p, Xi, fi, Xe, fe):  # any method: the stored equation on the held-out points
    import sympy as sp; xs = sp.symbols(f"x1:{p + 1}"); e = sp.sympify(expr, locals={v.name: v for v in xs} | dict(square=lambda a: a ** 2)); g = sp.lambdify(xs, e, ["scipy", "numpy"]); ev = lambda Z: np.broadcast_to(np.asarray(g(*Z.T), float), len(Z))
    with np.errstate(all="ignore"): (si, ai), (se, ae) = err(ev(Xi), fi), err(ev(Xe), fe)
    return dict(rse_in=si, rae_in=ai, rse_ex=se, rae_ex=ae, length=sum(1 for _ in sp.preorder_traversal(e)))
def one(method, i, s, T):
    X, y, (Xi, fi), (Xe, fe), m = E.data(i, int(s)); t = time.time(); out = {}
    if method in ("v2", "v2_told"):
        import bench_unified as U, bench_suites as BS; _, d = U.fit(X, y, m["noise"] if method == "v2_told" else "normal", budget=float(T)); st = d["st"]; expr = BS.equation(st, X.shape[1]); out = dict(strict=bool(U.check(d, Xi, fi, 1e-6)[0]), key=U.key(st)[:400], rule_noise=d["noise"])
    else: import breadth_base as BB; expr, out = BB.RUN[method](X, y, m, float(T))
    secs = time.time() - t; print(json.dumps(dict(expr=str(expr), secs_raw=round(secs, 1), status="ok") | out | measures(str(expr), X.shape[1], Xi, fi, Xe, fe)), flush=True)
def cal(k): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(k)], capture_output=True, check=True, cwd=CAL); return (time.time() - t) / REF[k]
def go(a):
    method, i, s, B, F = a; t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 8388608; exec timeout {int(B * F * 1.5 + 180)} "$@"', "_", sys.executable, "breadth_run.py", "one", method, i, str(s), str(B * F)], capture_output=True, text=True)
    r = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else dict(expr="", secs_raw=round(time.time() - t, 1), status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr else "crash: " + p.stderr[-300:])
    me = E.data(i, s)[4]; return dict(id=i, s=s, seed=me["seed"], cls=me["cls"], N=me["N"], p=me["p"], method=method, budget=B) | r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=round(F, 2))
def express():  # the truth as a graph of our grammar, constants started at their true values, refit to the noiseless f in range
    import graph_eml as G, breadth_truth as BT
    for i in E.IDS:
        X, y, (Xi, fi), _, m = E.data(i, 0); top, trees, th = BT.TRUTH[i]; M = G.Model(Xi, fi, "normal"); _, v, _ = M.fit(top, tuple(trees), np.array(th, float), tol=1e-15); K = len(trees)
        e = None if v is None else float(np.abs((np.exp if top else lambda z: z)(M.design(trees, v[1 + K:]) @ v[:1 + K]) - fi).max() / np.abs(fi).max())
        print(json.dumps(dict(id=i, cls=m["cls"], expressible=bool(e is not None and e < 1e-6), maxerr=e, top=top, graph=" + ".join(G.show(t) for t in trees), roots=K, constants=len(th))), flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "one": one(*sys.argv[2:6]); sys.exit()
    if sys.argv[1] == "express": express(); sys.exit()
    method, B = sys.argv[1], int(sys.argv[2]); path = f"results/breadth_{method}_{B}.jsonl"; done = {(r["id"], r["s"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    J = [(i, s) for s in (0, 1) for i in E.IDS if (i, s) not in done and (method != "pysr_pois" or E.EQ[i][0] == 10)][:int(os.environ.get("LIMIT", 10 ** 6))]
    with ThreadPool(4) as P, open(path, "a") as f:
        F = float(os.environ["HOST_FACTOR"]) if "HOST_FACTOR" in os.environ else float(np.median(P.map(cal, REF, chunksize=1))); print(method, B, "host factor", round(F, 2), len(J), "to run", flush=True)
        for r in P.imap_unordered(go, [(method, i, s, B, F) for i, s in J]): f.write(json.dumps(r) + "\n"); f.flush()
