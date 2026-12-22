"""Combined version (search-additive d0c08b9) on the 54 SRBench problems, 120 reference-host seconds.  usage: WT=dir python srb_combined.py NOISE  (0.01 | 0)
WT/comb = branch srbench (fixed srbench.py: data, split, solved check) with graph_eml.py, bench_unified.py, bench_suites.py of d0c08b9; WT/v2 = the calibration code.
fit(X, y, "normal", budget = .92 x 120 x F) as srbench.py's v2b method; F, 4 processes, 1 thread, max_gb = 8 as in grid_v2new.py.  secs = fit time / F; secs > 120 does not count at 120 s.
Rows: results/grid_combined_srbench{0,1}.jsonl (equation, model, key, constants uncut)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
import grid_v2new as V
ROOT, CODE, FILES = V.ROOT, "d0c08b9", ("graph_eml.py", "bench_unified.py", "bench_suites.py")

def tree():
    d = f"{os.environ['WT']}/comb"
    if not os.path.exists(d): V.git(ROOT, "worktree", "add", "--detach", d, "origin/srbench"); V.git(d, "checkout", CODE, "--", *FILES)
    assert V.git(d, "diff", CODE, "--", *FILES) == "" and V.git(d, "diff", "origin/srbench", "--", "srbench.py", "data") == ""

def one(name, noise, B):  # runs with cwd = WT/comb
    sys.path[0] = os.getcwd()
    import resource, sympy as sp, srbench as S, bench_unified as U, bench_suites as BS
    assert all(m.__file__.startswith(os.getcwd() + "/") for m in (S, U, BS))
    X, y, Xt, yt, ft, truth, s = S.load(name, noise, 0); t = time.time(); _, d = U.fit(X, y, "normal", budget=B); raw = time.time() - t; st = d["st"]; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    eq = BS.equation(st, X.shape[1]); model = sp.sympify(eq, locals={f"x{j + 1}": v for j, v in enumerate(s)}); mu = np.nan_to_num(np.asarray(U.pred(st, Xt), float), nan=0, posinf=0, neginf=0)
    print(json.dumps(dict(p=len(s), secs=round(raw, 1), status="ok", equation=eq, model=str(model), truth=str(truth), key=U.key(st), constants=st.v.tolist(), rule_noise=d["noise"], lp=round(float(st.lp), 2), expanded=bool(d["expanded"]), sweeps=d["sweeps"],
                          r2_test=S.r2(yt, mu), r2_clean=S.r2(ft, mu), acc=bool(S.r2(yt, mu) > .999), rss_mb=rss) | dict(zip(("solved", "solved_clean"), S.solved(truth, model))), default=lambda o: o.item()), flush=True)

def go(a):
    name, noise, F = a; t = time.time(); out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+")
    p = subprocess.Popen(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {int(1.5 * 120 * F) + 220} "$@"', "_", sys.executable, os.path.abspath(__file__), "one", name, str(noise), str(.92 * 120 * F)], cwd=f"{os.environ['WT']}/comb", stdout=out, stderr=err)
    _, status, ru = os.wait4(p.pid, 0); rc = p.returncode = os.waitstatus_to_exitcode(status); out.seek(0); err.seek(0); e = err.read()
    res = json.loads(out.read().strip().splitlines()[-1]) if rc == 0 else dict(secs=round(time.time() - t, 1), solved=False, solved_clean=False, acc=False, equation="", status="timeout" if rc == 124 else "oom" if "MemoryError" in e or rc in (-9, 137) else f"crash {rc}: {e[-600:]}", rss_mb=ru.ru_maxrss // 1024)
    return dict(method="combined", problem=name, seed=0, noise=noise, budget=120) | res | dict(secs=round(res["secs"] / F, 1), secs_raw=res["secs"], host_factor=round(F, 3), code=CODE)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], float(sys.argv[3]), float(sys.argv[4])); sys.exit()
    noise = float(sys.argv[1]); assert noise in (0, .01); tree(); sys.path.append(f"{os.environ['WT']}/comb"); os.chdir(f"{os.environ['WT']}/comb"); import srbench as S; assert len(S.SUBSET) == 54
    path = f"{ROOT}/results/grid_combined_srbench{int(noise > 0)}.jsonl"; done = {r["problem"] for r in map(json.loads, open(path))} if os.path.exists(path) else set(); J = [n for n in S.SUBSET if n not in done]
    with ThreadPool(4) as P:
        F = V.cal(P); print("host factor", round(F, 3), len(J), "runs", flush=True)
        for r in P.imap_unordered(go, [(n, noise, F) for n in J]): open(path, "a").write(json.dumps(r) + "\n"); print(r["problem"], r["status"][:80], r["secs"], r["rss_mb"], flush=True)
    print("ALL DONE", flush=True)
