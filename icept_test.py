"""Trial of Model.icept (intercept yes / no on the reported state). One fit per data set, both answers scored, so the comparison is exactly paired.
usage: WT=dir python icept_test.py   (WT/ic = branch grid-mae with this branch's graph_eml.py, bench_unified.py; WT/v2 = rand-bench-2 for the host factor) -> results/icept_test.jsonl
Development data only: classic seeds 0-2 (240), random draws sim_rand seeds 20000-20099 (100). Limit 120 reference s x 1.5 (this model has no budget argument; a timeout drops the row from both arms).
Per arm (free = as fitted, test = after icept): right (bench_unified.check, 1e-6; a wrongly dropped intercept fails it), MSE and MAE in range and in extrapolation relative to the median predictor.
truth_icept (only when the free answer is right): |intercept| of the refit to the noiseless target > 1e-6 max|f|."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
ROOT = os.path.dirname(os.path.abspath(__file__)); OUT = f"{ROOT}/results/icept_test.jsonl"
def one(s, c, k):
    sys.path[0] = os.getcwd(); import graph_eml as G, bench_unified as U, bench_suites as BS, grid_v2 as GV, grid_mae as GM, bench_rand as BR
    X, y, pts = GM.data(s, c, k); med = np.median(y)
    if s == "random": D = BR.sim_rand(k); noise, Xg, fg = BR.FIT[D["meta"]["noise_family"]], D["Xt"], D["ft"]
    else: Xv, yv, noise, Xg, fg, _ = GV.data(s, c, k); assert np.array_equal(Xv, X)
    t = time.time(); d = U.fit(X, y, noise, seed=k)[1]; secs = time.time() - t; st = d["st"]; K = len(st.trees); out = dict(secs=round(secs, 1), rule_noise=d["noise"], top=int(st.top), key=U.key(st))
    if not st.top and d["noise"] != "poisson" and 0 not in dict(st.fix):  # t^2 of the intercept: (rss0 - rss1) / (rss1 / (N - d)), d = reals of the free fit
        from fractions import Fraction; m = d["m"]; s0 = m.state(st.top, st.items(), ((0, Fraction(0)), *st.fix)); rss = lambda q: float((r := m.res(q.top, m.design(q.trees, q.v[1 + K:]) @ q.v[:1 + K])) @ r)
        if s0.lev > -G.INF: out |= dict(rss0=rss(s0), rss1=rss(st), t2=(rss(s0) - rss(st)) / (rss(st) / (len(y) - len(st.v) + len(st.fix))))
    for arm, q in (("free", st), ("test", d["m"].icept(st))):
        r = dict(d, st=q); ok = bool(U.check(r, Xg, fg, 1e-6)[0]); out[arm] = dict(right=ok, icept=0 not in dict(q.fix), a=float(q.v[0]), expr=BS.equation(q, X.shape[1]))
        for n, (Z, f) in zip(("in", "ex"), pts): pr = U.pred(q, Z); bad = not np.isfinite(pr).all(); out[arm] |= {"mse_" + n: 1. if bad else float(((pr - f) ** 2).mean() / ((med - f) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - f).mean() / np.abs(med - f).mean())}
    if out["free"]["right"]: _, vf, _ = G.Model(Xg, fg).fit(st.top, st.trees, st.v[1 + K:], tol=1e-15); out["truth_icept"] = bool(abs(vf[0]) > 1e-6 * np.abs(fg).max()); out["a_true"] = float(vf[0])
    print(json.dumps(out), flush=True)
def go(a):
    s, c, k, F = a; p = subprocess.run(["bash", "-c", f'ulimit -v 9000000; exec timeout {int(180 * F) + 60} "$@"', "_", sys.executable, os.path.abspath(__file__), "one", s, c, str(k)], cwd=f"{os.environ['WT']}/ic", capture_output=True, text=True)
    return dict(suite=s, case=c, seed=k, host_factor=round(F, 2)) | (json.loads(p.stdout.splitlines()[-1]) | dict(status="ok") if p.returncode == 0 else dict(status="timeout" if p.returncode == 124 else "crash: " + p.stderr[-300:]))
if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]: one(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()
    sys.path.append(f"{os.environ['WT']}/ic"); import grid_mae as GM; done = {(r["suite"], r["case"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    J = [j for j in [("classic", c, k) for c, k in GM.CELL["classic"] if k < 3] + [("random", "rand_rand", k) for k in range(20000, 20100)] if j not in done]
    def cal(_): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=f"{os.environ['WT']}/v2", capture_output=True, check=True); return (time.time() - t) / 20.3
    with ThreadPool(4) as P, open(OUT, "a") as f:
        F = float(np.median(P.map(cal, range(4), chunksize=1))); print("host factor", round(F, 2), len(J), "runs", flush=True)
        for r in P.imap_unordered(go, [(*j, F) for j in J]): f.write(json.dumps(r) + "\n"); f.flush()
