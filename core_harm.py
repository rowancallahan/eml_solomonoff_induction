"""Harm check of the group code: GROUP=1 against off, interleaved. usage: python core_harm.py run (resumable) | table -> results/core_harm.jsonl.  HOST_FACTOR = host factor. Definitions: notes/core_poly.md."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, collections, numpy as np
from multiprocessing.pool import ThreadPool
OUT = "results/core_harm.jsonl"; F = float(os.environ.get("HOST_FACTOR", 1))
def jobs():
    import bench_linreg as L
    return [("classic", i) for i in range(0, 240, 3)] + [("linreg", i) for i in range(5 * len(L.REGIMES))] + [("rand", s) for s in range(4100, 4160)] + [("new_forms", i) for i in range(0, 210, 3)]
def one(suite, i):
    import bench_unified as U, graph_eml as G; B = 120 * F; kw = {}
    if suite == "linreg":
        import bench_linreg as L; name = list(L.REGIMES)[i // 5]; k = i % 5; X, y, Xt, _, b, g = L.sim(seed=k, **L.REGIMES[name]); ft = 1 + Xt @ b + (0 if g is None else g[2] * Xt[:, g[0]] * Xt[:, g[1]])
        t = time.time(); r = U.fit1(X, y, "normal", chains=2, seed=k, budget=B); secs = time.time() - t; st = r["st"]
        want = [("x", int(j)) for j in np.flatnonzero(b)] + ([] if g is None else [G.canon(("mul", ("x", int(g[0])), ("x", int(g[1]))))]); ok = st.top == 0 and sorted(map(repr, st.trees)) == sorted(map(repr, want)); nt = len(want)
    else:
        if suite == "rand": import bench_rand as BR; D = BR.sim_rand(i); X, y, Xt, ft, nz, name, k = D["X"], D["y"], D["Xt"], D["ft"], BR.FIT[D["meta"]["noise_family"]], D["truth"], i; nt = len(D["terms"])
        else: import rand_like as R; X, y, Xt, ft, nz, me, k = R.cell(suite, i); name, nt = me["law"], None
        t = time.time(); _, r = U.fit(X, y, nz, seed=k, budget=B); secs = time.time() - t; st = r["st"]; ok = U.check(r, Xt, ft, 1e-6)[0] and (suite != "rand" or len(st.trees) <= nt)
    q = float(((U.pred(st, Xt) - ft) ** 2).mean() / ((np.median(y) - ft) ** 2).mean())
    print("ROW " + json.dumps(dict(name=name, exact=bool(ok), mse=q if np.isfinite(q) else 1., secs=round(secs / F, 1), key=U.key(st), K=len(st.trees), nt=nt, lp=round(st.lp, 2))))
def job(a):
    suite, i, g = a; t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 10000000; exec timeout -s KILL {round(300 * F)} "$@"', "_", sys.executable, "core_harm.py", "one", suite, str(i)], env=os.environ | dict(GROUP="1" if g else ""), capture_output=True, text=True)
    L = [json.loads(l[4:]) for l in p.stdout.splitlines() if l[:4] == "ROW "]; return dict(suite=suite, i=i, group=g, host=F) | (dict(status="ok") | L[0] if L else dict(status="fail: " + p.stderr[-200:], exact=False, mse=1., secs=round((time.time() - t) / F, 1), key="", K=0, nt=None, lp=None))
def table():
    D = collections.defaultdict(dict); [D[r["suite"], r["i"]].__setitem__(r["group"], r) for r in map(json.loads, open(OUT))]; P = {k: v for k, v in D.items() if len(v) == 2}; late = lambda r: r["status"] != "ok" or r["secs"] > 138
    ex = lambda r: r["exact"] and not late(r); q = lambda r: 1. if late(r) else min(1., r["mse"])
    print("| suite | n | right: off, on | on only / off only | capped mean MSE: off, on, ratio | median MSE: off, on | failed or late: off, on |\n|" + "---|" * 7)
    for s in ["classic", "linreg", "rand", "new_forms", None]:
        V = [v for k, v in P.items() if s in (None, k[0])]
        if V: a, b = [[q(v[g]) for v in V] for g in (0, 1)]; e = [(ex(v[0]), ex(v[1])) for v in V]; print(f"| {s or 'all'} | {len(V)} | {sum(x for x, _ in e)}, {sum(y for _, y in e)} | {sum(y and not x for x, y in e)} / {sum(x and not y for x, y in e)} | {np.mean(a):.4f}, {np.mean(b):.4f}, {np.mean(b) / np.mean(a):.3f} | {np.median(a):.2g}, {np.median(b):.2g} | {sum(late(v[0]) for v in V)}, {sum(late(v[1]) for v in V)} |")
if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "table": table()
    else:
        done = {(r["suite"], r["i"], r["group"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
        with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(OUT, "a") as f:
            for r in P.imap_unordered(job, [(*j, g) for j in jobs() for g in (0, 1) if (*j, g) not in done]): f.write(json.dumps(r) + "\n"); f.flush()
