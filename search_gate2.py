"""The 3-nat gate of graph_eml.fast (notes/search_gate.md). usage: python search_gate.py run ARMS_DIR OUT.jsonl JOBS.txt | one ARM_DIR SUITE CASE SEED | cal
ARMS_DIR holds one directory per arm with its graph_eml.py; all other files are this branch's. JOBS: lines 'SUITE CASE SEED'. Every arm of a job runs back to back in one worker; the order of the arms rotates.
Environment: CAP seconds (300; x host factor = first-host seconds of grid_v2.py, rand-bench-2; whole run), or PERFIT=1: per fit; MEM in GB (4.5), JOBS runs at a time (3).
BUDGET=1: the arm's own time and memory limits (branch speed: fast(budget=, max_gb=)) with CAP x host factor per draw, both fits; the process is killed 300 s later. An arm may bring its own bench_unified.py. secs = fits only. recovered = domain-rule MAP, strict check; gen = the same with the generating noise. in_ / ex (rand) = MAE to the noiseless truth / MAE of median(y_train), on Xt / Xe, mse_in, mse_ex = the same with squared error; 1 if not finite or cut (notes/grid_mae.md, branch grid-mae)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, signal, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
CAP, MEM, JOBS, PERFIT = float(os.environ.get("CAP", 300)), float(os.environ.get("MEM", 4.5)), int(os.environ.get("JOBS", 3)), "PERFIT" in os.environ
REF = {104: 35.0, 109: 20.3, 111: 24.4, 112: 20.7}
def cal(i): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], capture_output=True, check=True); return (time.time() - t) / REF[i]
def one(arm, suite, case, seed):
    sys.path.insert(0, arm); import graph_eml as G; assert os.path.dirname(G.__file__) == os.path.abspath(arm), G.__file__
    import bench_unified as U; seed = int(seed); extra, Zex, want = {}, None, None; f1, U.fit1, per = U.fit1, lambda *a, **k: (signal.alarm(int(float(os.environ["ALARM"]))) if "ALARM" in os.environ else 0, r := f1(*a, **k), per.append(round(r["secs"], 1)), signal.alarm(0))[1], []
    kw = dict(budget=float(os.environ["SECS"]), max_gb=MEM) if "SECS" in os.environ else {}; tol, n = 1e-6, "normal"
    if suite == "rand":
        import bench_rand as BR; D = BR.draw(seed, case); n = BR.FIT[D["meta"]["noise_family"]]; X, y, Xg, fg = D["X"], D["y"], D["Xt"], D["ft"]; Zin, Zex = (Xg, fg), (D["Xe"], D["fe"]); extra = D["meta"] | dict(truth=D["truth"])
    if suite == "classic": import bench_classic as BC; k, l = case.split("|"); X, y, Xg, fg = BC.data(list(BC.T)[int(k)], float(l), seed); Zin = Xg, fg
    if suite == "wide": import bench_wide as BW; k, z = case.split("|"); X, y, Xg, fg = BW.data(list(BW.T)[int(k)], z, seed); n, tol = "lognormal" if z == "rel" and y.min() > 0 else "normal", 1e-8; Zin = Xg, fg
    if suite == "odd": import bench_odd as BO; D = BO.sim(list(BO.TRUTHS)[int(case)], seed); X, y, Xg, fg = D["X"], D["y"], D["Xg"], D["fg"]; Zin, Zex = (D["Xi"], D["fi"]), (D["Xe"], D["fe"])
    if suite == "autofe": import bench_autofe as BA; X, y, Xg, fg, _, fam, _ = BA.sim(case, 5, 1000, 10, seed); n = "lognormal" if fam == "lognormal" else "normal"; Zin = Xg, fg
    if suite == "linreg":
        import bench_linreg as BL; X, y, Xg, _, beta, g = BL.sim(seed=seed, **BL.REGIMES[case]); fg = 1 + Xg @ beta + (0 if g is None else g[2] * Xg[:, g[0]] * Xg[:, g[1]]); Zin = Xg, fg
        want = [("x", int(j)) for j in np.flatnonzero(beta)] + ([] if g is None else [G.canon(("mul", ("x", int(g[0])), ("x", int(g[1]))))])
    t = time.time(); a, d = (r := U.fit1(X, y, n, chains=2, seed=seed, **kw), r) if want else U.fit(X, y, n, seed=seed, **kw); secs = time.time() - t; st = d["st"]; C = {id(r): U.check(r, Xg, fg, tol) for r in (a, d)}
    ok = lambda r: bool(r["st"].top == 0 and sorted(map(repr, r["st"].trees)) == sorted(map(repr, want)) if want else C[id(r)][0] and (suite != "rand" or case == "law" or len(r["st"].trees) <= BR.nroots(D["terms"], r["st"].top)))
    e = lambda Z, k: float(q) if np.isfinite(q := (np.abs(U.pred(st, Z[0]) - Z[1]) ** k).mean() / (np.abs(np.median(y) - Z[1]) ** k).mean()) else 1.; extra |= dict(in_=e(Zin, 1), mse_in=e(Zin, 2)) | (dict(ex=e(Zex, 1), mse_ex=e(Zex, 2)) if Zex else {})
    U.emit(extra | dict(secs=round(secs, 1), secs_fits=per, recovered=ok(d), gen=ok(a), covered90=C[id(d)][1]["covered90"] if ok(d) and C[id(d)][1] else None, length=sum(len(G.nodes(q)) for q in st.trees) + len(st.trees) + st.top, bits=float(G.bits(st.trees, X.shape[1])), key=U.key(st)[:300], lp=round(st.lp, 2), lev=round(st.lev, 2), gen_lp=round(a["st"].lp, 2), expanded=a["expanded"], status="ok"))
def run(arms, out, jobs):
    A = sorted(os.listdir(arms)); J = [l.split() for l in open(jobs)]; assert len(J) == len(set(map(tuple, J)))
    with ThreadPool(4) as P4, ThreadPool(JOBS) as P, open(out, "a") as f:
        F = float(os.environ.get("FACTOR", 0)) or float(np.median(P4.map(cal, REF, chunksize=1)));  # FACTOR: a host factor measured before (calibrating next to other jobs overstates it)
        print("host factor", round(F, 2), flush=True)
        def go(ij):
            i, j = ij
            for a in A[i % len(A):] + A[:i % len(A)]:
                t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v {int(MEM * 1e6)}; ' + (f'SECS={CAP * F} exec timeout {CAP * F + 300} "$@"' if "BUDGET" in os.environ else f'ALARM={CAP * F} exec "$@"' if PERFIT else f'exec timeout {CAP * F} "$@"'), "_", sys.executable, sys.argv[0], "one", f"{arms}/{a}", *j], capture_output=True, text=True); assert p.returncode in (0, 124, -14) or "MemoryError" in p.stderr, p.stderr[-1500:]
                r = json.loads(p.stdout) if p.returncode == 0 else dict(secs=round(time.time() - t, 1), recovered=False, gen=False, status="timeout" if p.returncode in (124, -14) else "memory", in_=1., ex=1., mse_in=1., mse_ex=1.)
                f.write(json.dumps(dict(arm=a, suite=j[0], case=j[1], seed=int(j[2])) | r | dict(secs=round(r["secs"] / F, 1), secs_raw=r["secs"], host_factor=round(F, 2), cap=CAP, mem_gb=MEM)) + "\n"); f.flush()
        P.map(go, list(enumerate(J)), chunksize=1)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
