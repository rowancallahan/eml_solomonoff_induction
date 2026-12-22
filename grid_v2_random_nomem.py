"""Unfinished v2 rows of results/grid_v2_random.jsonl rerun with no memory cap, 1800 s wall. usage: python grid_v2_random_nomem.py [one SEED]
Call, data and strict rule of bench_rand.run (the Lasso baselines are not run): domain-rule MAP, check at 1e-6, roots <= true terms.
secs_raw = wall of the whole child process; host_factor = `rand_like.py fair_term 109` time / 20.3 s (3 runs at each start, 1 per hour, latest used);
secs = secs_raw / host_factor; cap = 1800 * host_factor raw s. peak_gb = child max RSS / 1e9."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
SEEDS = [37, 89, 98, 115, 119, 132, 201, 23, 25, 34, 65, 104, 117, 128, 142, 143, 149, 163]
OUT, LOG, CAP, REF = "results/grid_v2_random_nomem.jsonl", "results/grid_v2_random_nomem_calib.jsonl", 1800, 20.3

def one(seed):
    import bench_rand as BR, bench_unified as U
    D = BR.sim_rand(seed); t = time.time(); _, r = U.fit(D["X"], D["y"], BR.FIT[D["meta"]["noise_family"]], seed=seed); fs = time.time() - t
    ok, info = U.check(r, D["Xt"], D["ft"], 1e-6); st = r["st"]
    U.emit(dict(exact=bool(ok and len(st.trees) <= BR.nroots(D["terms"], st.top)), maxerr=info and info["maxerr"], expr=U.key(st)[:400], truth=D["truth"], rule_noise=r["noise"], fit_secs_raw=round(fs, 1)))

def meta(seed):
    import bench_rand as BR
    D = BR.sim_rand(seed); return dict(D["meta"], truth=D["truth"])

def alone(m): return m["p"] == 100 or (m["p"] == 50 and m["N"] == 1000)
def together(a, b): return not alone(a) and not alone(b) and not (a["p"] == b["p"] == 50)  # two p=50 runs: ~7.6 GB each, host has 15

def start(args, name):
    f = open(f"{os.environ['TMP_DIR']}/{name}", "w+")
    p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, preexec_fn=lambda: open("/proc/self/oom_score_adj", "w").write("1000"))
    return dict(p=p, f=f, t=time.time())

def done(j):
    pid, status, ru = os.wait4(j["p"].pid, os.WNOHANG)
    if not pid: return None
    j["f"].seek(0); return os.waitstatus_to_exitcode(status), time.time() - j["t"], ru.ru_maxrss * 1024 / 1e9, j["f"].read()

def calib_start(): return start([sys.executable, "rand_like.py", "fair_term", "109"], "calib.out")
def calib_log(secs, running): F = secs / REF; open(LOG, "a").write(json.dumps(dict(at=time.strftime("%F %T"), secs=round(secs, 1), host_factor=round(F, 3), running=running)) + "\n"); return F

def main():
    rows = [json.loads(l) for l in open("results/grid_v2_random.jsonl")]; assert sorted(SEEDS) == sorted(r["seed"] for r in rows if r["status"] != "ok")
    had = {json.loads(l)["seed"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo, M = [s for s in SEEDS if s not in had], {s: meta(s) for s in SEEDS}
    ts = []
    for _ in range(3):
        j = calib_start(); assert j["p"].wait() == 0; ts.append(time.time() - j["t"])
    F, last, cal, run, solo = calib_log(float(np.median(ts)), []), time.time(), None, {}, set()
    while todo or run:
        if cal is None and time.time() - last > 3600: cal = calib_start()
        if cal and (d := done(cal)): assert d[0] == 0, d[3]; F, last, cal = calib_log(d[1], list(run)), time.time(), None
        while todo and len(run) < 2:  # strict order: the next seed waits until it may share the host
            s = todo[0]
            if run and (solo & ({s} | set(run)) or not all(together(M[s], M[o]) for o in run)): break
            todo.pop(0); run[s] = start(["timeout", "-k", "10", str(round(CAP * F)), sys.executable, __file__, "one", str(s)], f"seed{s}.out") | dict(F=F)
            print(time.strftime("%T"), "start", s, "factor", round(F, 2), flush=True)
        for s, j in list(run.items()):
            if not (d := done(j)): continue
            rc, wall, gb, out = d; del run[s]; killed = rc in (-9, 137) and wall < CAP * j["F"]
            if killed and s not in solo: solo.add(s); todo.insert(0, s); print("killed by host, rerun alone", s, round(gb, 2), flush=True); continue
            timed = rc == 124 or (rc in (-9, 137) and not killed); assert rc == 0 or timed or killed, (s, rc, out[-2000:])
            res = json.loads(out.strip().splitlines()[-1]) if rc == 0 else dict(exact=False, maxerr=None, expr="", truth=M[s]["truth"], rule_noise=None, fit_secs_raw=None)
            row = dict(suite="random", case="rand_rand", seed=s, method="v2", budget=CAP, code="7f6ec0d", fam=M[s]["fam"], p=M[s]["p"], N=M[s]["N"], status="ok" if rc == 0 else "timeout" if timed else "oom",
                       secs_raw=round(wall, 1), host_factor=round(j["F"], 2), secs=round(wall / j["F"], 1), peak_gb=round(gb, 2)) | res
            open(OUT, "a").write(json.dumps(row) + "\n"); print(time.strftime("%T"), "done", s, row["status"], row["exact"], row["secs"], row["peak_gb"], flush=True)
        time.sleep(1)

if __name__ == "__main__": one(int(sys.argv[2])) if sys.argv[1:2] == ["one"] else main()
