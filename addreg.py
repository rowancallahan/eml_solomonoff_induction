"""No-harm check of the factor screen: v2 (graph_eml.py at 7f6ec0d) vs cand (graph_eml.py at 5e87d68), paired. usage: WT=dir python addreg.py SUITE...
Two worktrees of BASE that differ only in graph_eml.py. Runner, data, check, caps (300 s first-host / 4.5 GB, 4 processes) and host calibration are grid_v2.py's (new_forms data: rand_like.py).
Both versions of a case are queued back to back (order alternates), so they run at about the same time. Resumable: a case with only one of its two rows is rerun for both.
Added to each row: lp / logZ of the answer (lp = domain-rule MAP, same posterior in both versions), peak resident memory, start time."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, itertools, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
ROOT, BASE, CODE = os.path.dirname(os.path.abspath(__file__)), "493a3e1", dict(v2="7f6ec0d", cand="5e87d68")

def git(d, *a): return subprocess.check_output(["git", "-C", d, *a], text=True).strip()
def trees():  # make / verify the two worktrees
    for v in CODE:
        d = f"{os.environ['WT']}/{v}"
        if not os.path.exists(d):
            git(ROOT, "worktree", "add", "--detach", d, BASE)
            if v == "cand": git(d, "checkout", CODE[v], "--", "graph_eml.py")
    V, C = (f"{os.environ['WT']}/{v}" for v in CODE)
    assert git(V, "rev-parse", "HEAD") == git(C, "rev-parse", "HEAD") == git(ROOT, "rev-parse", BASE)
    assert git(V, "diff", "HEAD", "--name-only") == "" and git(C, "diff", "HEAD", "--name-only") == "graph_eml.py"
    assert git(V, "diff", CODE["v2"], "--", "graph_eml.py") == "" and git(C, "diff", CODE["cand"], "--", "graph_eml.py") == ""
    assert not git(V, "ls-files", "--others", "--exclude-standard") and not git(C, "ls-files", "--others", "--exclude-standard")

def one(s, c, k):  # runs with cwd = a worktree
    sys.path[0] = os.getcwd()
    import graph_eml as G, bench_unified as U, grid_v2 as GV
    assert all(m.__file__.startswith(os.getcwd() + "/") for m in (G, U, GV))
    X, fit, fit1, emit, data = {}, U.fit, U.fit1, U.emit, GV.data
    def rec1(*a, **kw): r = fit1(*a, **kw); X.update(lp=r["st"].lp, logZ=r["logZ"]); return r
    def rec(*a, **kw): g, d = fit(*a, **kw); X.update(lp=d["st"].lp, logZ=d["logZ"], lp_gen=g["st"].lp); return g, d
    def new(s, c, k):
        if s != "new_forms": return data(s, c, k)
        import rand_like as L, new_forms as NF; n, l = c.split("|"); i = list(itertools.product(NF.NEW, L.BC.LVL, (0, 1, 2))).index((n, float(l), k))
        x, y, Xt, ft, noise, meta, seed = L.cell("new_forms", i); assert (meta["law"], meta["lvl"], seed) == (n, float(l), k); return x, y, noise, Xt, ft, 1e-6
    U.fit, U.fit1, U.emit, GV.data = rec, rec1, lambda row: emit(row | X), new
    GV.one(s, c, k)

def jobs(s):
    import grid_v2 as GV
    if s == "new_forms":
        import new_forms as NF, bench_classic as BC; J = [(f"{n}|{l}", k) for n, l, k in itertools.product(NF.NEW, BC.LVL, range(3))]; assert len(J) == 210
    else: J = GV.jobs(s)
    return sorted(J, key=lambda j: j[1]) if s in ("classic", "wide", "new_forms") else list(J)

def go(a):
    v, s, c, k, F = a; t = time.time(); out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+")
    p = subprocess.Popen(["bash", "-c", f'ulimit -v 4500000; exec timeout {300 * F} "$@"', "_", sys.executable, os.path.abspath(__file__), "one", s, c, str(k)], cwd=f"{os.environ['WT']}/{v}", stdout=out, stderr=err)
    _, status, ru = os.wait4(p.pid, 0); rc = p.returncode = os.waitstatus_to_exitcode(status); out.seek(0); err.seek(0); e = err.read()
    res = json.loads(out.read()) if rc == 0 else dict(secs=round(time.time() - t, 1), exact=False, maxerr=None, expr="", status="timeout" if rc == 124 else "oom" if "MemoryError" in e or rc in (-9, 137) else f"crash {rc}: {e[-300:]}")
    return v, dict(suite=s, case=c, seed=k, method=v, budget=300) | res | dict(secs=round(res["secs"] / F, 1), secs_raw=res["secs"], host_factor=round(F, 3), code=CODE[v], peak_mb=ru.ru_maxrss // 1024, started=round(t))

def cal(i):
    import grid_v2 as GV
    t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], cwd=f"{os.environ['WT']}/v2", capture_output=True, check=True); return (time.time() - t) / GV.REF[i]

def suite(s, P):
    import grid_v2 as GV
    trees(); path = {v: f"{ROOT}/results/addreg_{v}_{s}.jsonl" for v in CODE}; R = {v: [json.loads(l) for l in open(p)] if os.path.exists(p) else [] for v, p in path.items()}
    done = set.intersection(*[{(r["case"], r["seed"]) for r in R[v]} for v in CODE])
    for v in CODE: open(path[v], "w").writelines(json.dumps(r) + "\n" for r in R[v] if (r["case"], r["seed"]) in done)
    J = [j for j in jobs(s) if j not in done]
    if not J: return
    F = float(np.median(P.map(cal, GV.REF, chunksize=1))); print(s, "host factor", round(F, 3), len(J), "cases", flush=True)
    files = {v: open(path[v], "a") for v in CODE}
    for v, r in P.imap_unordered(go, [(v, s, *j, F) for i, j in enumerate(J) for v in (list(CODE) if i % 2 == 0 else list(CODE)[::-1])]):
        files[v].write(json.dumps(r) + "\n"); files[v].flush(); print(s, v, r["case"], r["seed"], r["status"][:60], r["exact"], r["secs"], r["peak_mb"], flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], int(sys.argv[4])); sys.exit()
    with ThreadPool(4) as P:
        for s in sys.argv[1:]: suite(s, P)
    print("ALL DONE", flush=True)
