"""The 3-nat gate of graph_eml.fast (notes/search_gate.md). usage: python search_gate.py run ARMS_DIR OUT.jsonl JOBS.txt | one ARM_DIR SUITE CASE SEED | cal
ARMS_DIR holds one directory per arm with its graph_eml.py; all other files are this branch's. JOBS: lines 'SUITE CASE SEED'. Every arm of a job runs back to back in one worker; the order of the arms alternates.
Cap 300 s x host factor (first-host seconds of grid_v2.py, rand-bench-2) and 4.5 GB. secs = fits only. recovered = domain-rule MAP, strict check; gen = the same with the generating noise."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
REF = {104: 35.0, 109: 20.3, 111: 24.4, 112: 20.7}
def cal(i): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], capture_output=True, check=True); return (time.time() - t) / REF[i]
def one(arm, suite, case, seed):
    sys.path.insert(0, arm); import graph_eml as G; assert os.path.dirname(G.__file__) == os.path.abspath(arm), G.__file__
    import bench_unified as U; seed = int(seed); extra = {}
    if suite == "rand":
        import bench_rand as BR; D = BR.draw(seed, case); n = BR.FIT[D["meta"]["noise_family"]]; X, y, Xg, fg, tol = D["X"], D["y"], D["Xt"], D["ft"], 1e-6; extra = D["meta"] | dict(truth=D["truth"])
    if suite == "classic": import bench_classic as BC; k, l = case.split("|"); X, y, Xg, fg = BC.data(list(BC.T)[int(k)], float(l), seed); n, tol = "normal", 1e-6
    if suite == "wide": import bench_wide as BW; k, z = case.split("|"); X, y, Xg, fg = BW.data(list(BW.T)[int(k)], z, seed); n, tol = "lognormal" if z == "rel" and y.min() > 0 else "normal", 1e-8
    if suite == "linreg":
        import bench_linreg as BL; X, y, _, _, beta, g = BL.sim(seed=seed, **BL.REGIMES[case]); t = time.time(); r = U.fit1(X, y, "normal", chains=2, seed=seed); secs = time.time() - t
        want = [("x", int(j)) for j in np.flatnonzero(beta)] + ([] if g is None else [G.canon(("mul", ("x", int(g[0])), ("x", int(g[1]))))]); gen = rule = r["st"].top == 0 and sorted(map(repr, r["st"].trees)) == sorted(map(repr, want)); a = d = r
    else:
        t = time.time(); a, d = U.fit(X, y, n, seed=seed); secs = time.time() - t; ok = lambda r: bool(U.check(r, Xg, fg, tol)[0] and (suite != "rand" or case == "law" or len(r["st"].trees) <= BR.nroots(D["terms"], r["st"].top))); gen, rule = ok(a), ok(d)
    U.emit(extra | dict(secs=round(secs, 1), recovered=rule, gen=gen, key=U.key(d["st"])[:300], lp=round(d["st"].lp, 2), gen_lp=round(a["st"].lp, 2), expanded=a["expanded"], status="ok"))
def run(arms, out, jobs):
    A = sorted(os.listdir(arms)); J = [l.split() for l in open(jobs)]; assert len(J) == len(set(map(tuple, J)))
    with ThreadPool(3) as P, open(out, "a") as f:
        F = float(np.median(P.map(cal, REF, chunksize=1))); print("host factor", round(F, 2), flush=True)
        def go(ij):
            i, j = ij
            for a in A[::1 if i % 2 else -1]:
                t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 4500000; exec timeout {300 * F} "$@"', "_", sys.executable, "search_gate.py", "one", f"{arms}/{a}", *j], capture_output=True, text=True); assert p.returncode in (0, 124) or "MemoryError" in p.stderr, p.stderr[-1500:]
                r = json.loads(p.stdout) if p.returncode == 0 else dict(secs=round(time.time() - t, 1), recovered=False, gen=False, status="timeout" if p.returncode == 124 else "memory")
                f.write(json.dumps(dict(arm=a, suite=j[0], case=j[1], seed=int(j[2])) | r | dict(secs=round(r["secs"] / F, 1), secs_raw=r["secs"], host_factor=round(F, 2))) + "\n"); f.flush()
        P.map(go, list(enumerate(J)), chunksize=1)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
