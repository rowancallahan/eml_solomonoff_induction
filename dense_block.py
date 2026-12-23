"""a331ec8 and the dense linear hypothesis (dense_check.dense) on a synthetic block of the auditor (FAMILY = family_dense or family, in FAMILY_DIR; open development seeds). usage: python dense_block.py FIRST N k/n -> results/dense_block/HOST.jsonl (env HOST, WT; resumable, 4 processes, 120 reference seconds for ours, max_gb 8)
Row: the graph with the highest lp after the intercept test (expr, lp, logZ over all finite scored graphs), dense: its log evidence; errors against the noiseless target (Xt in range, Xe extrapolation) / variance of the target, not capped, of ours, dense, ridge and lasso (scikit-learn, CV)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, importlib, numpy as np; from multiprocessing.pool import ThreadPool
def one(s, B):
    np.seterr(all="ignore"); sys.path.append(os.environ["FAMILY_DIR"]); F = importlib.import_module(os.environ["FAMILY"]); import bench_unified as U, bench_suites as BS, real_cv as C, dense_check as DC
    D = F.draw(s); X, y, M = D["X"], D["y"], D["meta"]; e = lambda p: [float(np.mean((q - D[k]) ** 2) / D[k].var()) if np.isfinite(q).all() else None for q, k in zip(p, ("ft", "fe"))]; t = time.time(); m = U.fit1(X, y, "normal", budget=.92 * B); secs = time.time() - t; st = m["st"]
    n = len(D["Xt"]); lev, q = DC.dense(X, y, np.r_[D["Xt"], D["Xe"]]); r = dict(seed=s, cell=M["cell"], N=len(y), p=X.shape[1], noise=M["noise"], secs_raw=round(secs, 1), expr=BS.equation(st, X.shape[1]), K=len(st.trees), lp=float(st.lp), lpr=float(st.lpr), logZ=m["logZ"], dense_lev=lev, ours=e([U.pred(st, D[k]) for k in ("Xt", "Xe")]), dense=e([q[:n], q[n:]]))
    for k in ("ridge", "lasso"): f = getattr(C, k)(X, y, B)[k][0]; r[k] = e([f(D["Xt"]), f(D["Xe"])])
    print("ROW " + json.dumps(r, default=lambda o: o.item()))
def go(a):
    s, F = a; p = subprocess.run(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {int(180 * F) + 400} "$@"', "_", sys.executable, "-W", "ignore", __file__, "one", str(s), str(120 * F)], capture_output=True, text=True)
    return dict(seed=s, host_factor=round(F, 3), status="ok" if p.returncode == 0 else f"exit {p.returncode}: {p.stderr[-300:]}") | (json.loads(p.stdout.split("ROW ")[1]) if p.returncode == 0 else {})
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2]), float(sys.argv[3])); sys.exit()
    import real_cv as C; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    a, n = map(int, sys.argv[1:3]); k = [int(v) for v in sys.argv[3].split("/")]; os.makedirs("results/dense_block/live", exist_ok=True); f = f"results/dense_block/{os.environ['HOST']}.jsonl"; done = {r["seed"] for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    with ThreadPool(4) as P, open(f, "a") as o:
        F = C.cal(P); print("host factor", round(F, 3), flush=True)
        for r in P.imap_unordered(go, [(s, F) for s in range(a, a + n)[k[0]::k[1]] if s not in done]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["seed"], r.get("secs_raw"), r["status"], r.get("ours"), r.get("dense"), flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
