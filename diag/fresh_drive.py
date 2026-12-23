"""Development comparison on 870,000-870,119 (rules: notes/new_law_test_plan.md on grid-audit): a331ec8 ("ours"), the candidate ("cand" = a331ec8 + notes/round2.patch) and PySR ("pysr").  From synthesis new_law_drive.py (37ad88a): same limits, times and environment.
usage: HOST=.. /tmp/newlaw/py/bin/python diag/fresh_drive.py setup | run BLOCK.npz K/N OUT.jsonl | one METHOD BLOCK.npz SEED BUDGET(raw s)      needs /tmp/newlaw as made by new_law_env/setup.sh, and /tmp/newlaw/drv
The two versions of ours run on the same host, one straight after the other in the same slot, the order alternating from law to law.  4 slots, 1 thread each, 8 GB resident per fit.  Host factor before and after a shard; a change over 20%: OUT.drift.N, and the whole shard again.
A crash, an oom or a run over KILL reference seconds is that method's failure and is never rerun.  No equation in the log."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
NL = os.environ.get("NL", "/tmp/newlaw"); os.environ |= dict(JULIA_PKG_SERVER="", PYTHON_JULIAPKG_OFFLINE="yes", PYTHON_JULIAPKG_EXE=f"{NL}/julia/bin/julia", BMS_DIR=f"{NL}/bms"); SISSO_PY = f"{NL}/mamba/envs/sisso/bin/python"
import sys, json, time, hashlib, signal, resource, subprocess, tempfile, numpy as np
import threading; from multiprocessing.pool import ThreadPool; LOCK = threading.Lock()
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = f"{NL}/drv"; WT = f"{NL}/wt"; REF, BUDGET, KILL, GB = 20.3, 120, 200, 8
METHODS = ("ours", "cand", "pysr")
CODE = dict(ours="a331ec8e55416e81169177b7ee5ca248ddc38194", pysr="656966a3dd016d9c3fb3ea99d4289abbabe91eae", host="b3ada3167ea2cc996b2cea248d161fef34eec10d")  # host: rand_like.py, the reference job
PATCHED = {"infer.py": "4aa82c5c2ae03f626f99ec4fb5e7e88c2df59a7cc1a4134ae637e56308d1533a", "model.py": "afae3c7d00f2d774b3f00b07052e01fa62a9fd90069ea004c7eada615d2bcccb"}; CAND = CODE["ours"] + "+round2:" + PATCHED["infer.py"][:16]
def sh(*a, **k): return subprocess.run(a, check=True, stdout=subprocess.PIPE, text=True, **k).stdout.strip()
def setup():
    for m, c in CODE.items():
        if not os.path.exists(f"{WT}/{m}"): sh("git", "-C", ROOT, "worktree", "add", "--detach", f"{WT}/{m}", c)
        assert sh("git", "-C", f"{WT}/{m}", "rev-parse", "HEAD").startswith(c) and not sh("git", "-C", f"{WT}/{m}", "status", "--porcelain", "-uno"), m
    d = f"{WT}/cand_" + PATCHED["infer.py"][:8]
    if not os.path.exists(d): sh("git", "-C", ROOT, "worktree", "add", "--detach", d, CODE["ours"]); sh("git", "-C", d, "apply", f"{HERE}/notes/round2.patch")
    assert all(hashlib.sha256(open(f"{d}/{f}", "rb").read()).hexdigest() == h for f, h in PATCHED.items()) and sh("git", "-C", d, "diff", "--name-only").split() == sorted(PATCHED), "not the frozen candidate"
sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest()
def data(block, s): Z = np.load(block); X, y = Z[f"{s}_X"], Z[f"{s}_y"]; assert sha(X, y) == json.load(open(block.removesuffix(".npz") + "_sha256.json"))["sets"][str(s)]; return X, y

# each method: imports and warm-up, then returns fit(X, y, seed, B) -> row fields.  mse_train: from the package's own prediction, not from the printed equation (the grader compares the two)
err = lambda mu, y: float(np.mean((np.asarray(mu, float) - y) ** 2))
def sym(e, xs, th):  # bench_suites.sym with every digit of the constants (there: 6)
    import sympy as sp
    if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
    if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(float(next(th)), 17); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
    a = [sym(c, xs, th) for c in e[1:]]
    return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul,
                sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
def ours():
    import sympy as sp, bench_unified as U
    def fit(X, y, seed, B):
        d = U.fit(X, y, "normal", budget=.92 * B, seed=seed, max_gb=GB)[1]; st, K, p = d["st"], len(d["st"].trees), X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", positive=True); it = iter(st.v[1 + K:])
        F = lambda v: sp.Float(float(v), 17); e = F(st.v[0]) + sum(F(b) * sym(t, xs, it) for b, t in zip(st.v[1:], st.trees)); e = sp.exp(e) if st.top else e
        q = np.broadcast_to(sp.lambdify(xs, e, "numpy")(*X.T), len(y)); mu = U.pred(st, X); assert np.allclose(q, mu, rtol=1e-6, atol=1e-6 * np.abs(mu).max()), "printed equation is not the model's"
        return dict(expr=str(e), mse_train=err(mu, y), noise=d["noise"], intercept=bool(d["st"] is d["st0"]), n_scored=d["n_scored"])
    return fit
def pysr():
    import grid_pysr as P, pysr as Q; fit0, keep = Q.PySRRegressor.fit, []
    def kept(self, *a, **k): keep.append(self); return fit0(self, *a, **k)
    Q.PySRRegressor.fit = kept; P.warm()
    def fit(X, y, seed, B): P.R.BUDGET = B; _, front, best = P.fitp(X, y, seed, "pysr"); return dict(expr=best, mse_train=err(keep[-1].predict(X), y), front=front)
    return fit
def operon():
    import rand_base as rb, pyoperon.sklearn as ps; keep = []
    class Keep(ps.SymbolicRegressor):
        def fit(self, X, y): keep.append(self); return super().fit(X, y)
    ps.SymbolicRegressor = Keep
    def fit(X, y, seed, B):
        rb.BUDGET = round(B); rb.operon(X, y, seed); o = keep[-1]; assert o.model_selection_criterion == "minimum_description_length"; st = o.stats_; s = lambda m: o.get_model_string(m["tree"], 17)
        front = [dict(expr=s(m), length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m["bayesian_information_criterion"]), mdl=float(m["minimum_description_length"])) for m in o.pareto_front_]
        return dict(expr=o.get_model_string(o.model_, 17), mse_train=err(o.predict(X), y), front=front, generations=st["generations"])
    return fit
BMS_SET = {1: (10, None), 2: (10, None), 3: (3, None), 4: (8, None)}  # inputs -> (constants, prior file in BMS's Prior/; None = the package's own choice for that pair).  As in the grid; with 3 inputs the auditor's test on 30 old cases gave 14 right with 3 constants, 12 with 8
def bms():
    import baselines_fm as F; sys.path[:0] = [F.BMS_DIR, F.BMS_DIR + "/Prior"]; import bms as B0; BMS, used = B0.BMS, []
    def make(x, y, npar, seed, quiet): n, f = BMS_SET[x.shape[1]]; b = BMS(x, y, npar=n, prior_par=f and f"{F.BMS_DIR}/Prior/{f}", seed=seed, quiet=quiet); used.append((n, os.path.basename(b.config["prior_file"]))); return b
    B0.BMS = make
    def fit(X, y, seed, B): e, pred = F.m_bms(X, y, budget=B); return dict(expr=str(e), mse_train=err(pred(X), y), npar=used[-1][0], prior=used[-1][1])
    return fit
def sissopp():
    cap = lambda: resource.setrlimit(resource.RLIMIT_AS, (GB * 2 ** 30,) * 2)  # grid.py MEM: running out leads to the next lower rung
    def work(d, mode, rung, limit):  # -> result, or None if killed at the limit or out of memory (any other failure is a crash)
        p = subprocess.run(["timeout", "--foreground", "-s", "KILL", str(limit), SISSO_PY, "sisso_dims.py", d + "/X.npy", d + "/y.npy", mode, str(rung)], capture_output=True, text=True, preexec_fn=cap); lost = p.returncode in (-9, 137) or any(q in p.stderr for q in ("MemoryError", "bad_alloc", "Unable to allocate", "Cannot allocate", "Memory allocation"))
        assert lost or p.returncode == 0, p.stderr[-600:]; return None if lost else json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    def one_se(mse): F = np.nan_to_num(np.array(mse, float), nan=np.inf, posinf=np.inf); m = F.mean(0); i = m.argmin(); se = np.nan_to_num(F[:, i].std(ddof=1) / np.sqrt(len(F))); return int(np.argmax(m <= m[i] + se)) + 1  # grid.py, unchanged
    def fit(X, y, seed, B):
        d = tempfile.mkdtemp(); np.save(d + "/X.npy", X); np.save(d + "/y.npy", y); rung, dims = next((q, w) for q in (2, 1, 0) if (w := work(d, "fit", q, B))); mse = work(d, "cv", rung, 5 * B); assert mse, "cross-validation killed"; k = one_se(mse)
        return dict(expr=dims[k - 1]["expr"], mse_train=float(np.exp((dims[k - 1]["bic"] - (k + 1) * np.log(len(y))) / len(y))), dim=k, rung=rung, dims=dims)
    return fit
def one(m, block, s, B):
    t0 = time.time(); os.chdir(f"{WT}/{m}" if m != "cand" else f"{WT}/cand_" + PATCHED["infer.py"][:8]); sys.path[0] = os.getcwd(); X, y = data(block, s); f = globals()["ours" if m == "cand" else m](); t = time.time(); r = f(X, y, int(s), float(B)); print("ROW " + json.dumps(dict(secs_raw=time.time() - t, secs_start=t - t0) | r))

def tree_rss(pid):  # GB of the process and all its descendants
    P = {}
    for l in sh("ps", "-eo", "pid=,ppid=,rss=").splitlines(): a, b, c = map(int, l.split()); P[a] = (b, c)
    T = {pid}; n = 0
    while len(T) > n: n = len(T); T |= {a for a, (b, _) in P.items() if b in T}
    return sum(P[a][1] for a in T if a in P) / 2 ** 20
def job(m, block, s, F):
    with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
        t = time.time(); p = subprocess.Popen([sys.executable, __file__, "one", m, block, str(s), str(BUDGET * F)], stdout=o, stderr=e, start_new_session=True); peak, why = 0, None
        while p.poll() is None:
            time.sleep(.5); peak = max(peak, tree_rss(p.pid)); why = "oom" if peak > GB else "timeout" if time.time() - t > (KILL + 300 * (m == "pysr")) * F else None  # pysr: start-up compiles
            if why: os.killpg(p.pid, signal.SIGKILL); p.wait()
        o.seek(0); e.seek(0); R = [l for l in o if l.startswith("ROW ")]; err = e.read()
    # adapter fault: our SISSO++ worker cannot fall back to rung 1 with 3 or more inputs
    st = why or ("ok" if p.returncode == 0 and R else "oom_host" if p.returncode == -9 else "adapter fault" if m == "sissopp" and "did not select enough" in err else "crash"); r = json.loads(R[-1][4:]) if st == "ok" else dict(expr=None, secs_raw=time.time() - t, secs_start=None, error=err[-600:])
    return dict(seed=int(s), method=m, status=st, secs=round(r["secs_raw"] / F, 2), rc=p.returncode, peak_gb=round(peak, 2)) | r
def cal(P):
    def run(_): t = time.time(); sh(sys.executable, "rand_like.py", "fair_term", "109", cwd=f"{WT}/host"); return (time.time() - t) / REF
    return float(np.median(P.map(run, range(4), chunksize=1)))
PIN = dict(numpy="2.5.3", scipy="1.18.1", sympy="1.14.0", pandas="3.0.5", pysr="2.7.3", juliacall="0.9.36", pyoperon="0.6.2", python="3.13.18", bms="315b2d05af406e55cd2baac3e9264b3d715cd847", sisso="1.2.6-py313h8b23fff_4 2.5.5 3.13.16")
def versions():  # equal to PIN, or the driver stops
    import importlib.metadata as M; V = {q: M.version(q) for q in PIN if q not in ("python", "bms", "sisso")} | dict(python=sys.version.split()[0], bms=sh("git", "-C", f"{NL}/bms", "rev-parse", "HEAD") + sh("git", "-C", f"{NL}/bms", "status", "--porcelain", "-uno"),
        sisso=next(f for f in os.listdir(f"{NL}/mamba/envs/sisso/conda-meta") if f.startswith("sissopp-"))[8:-5] + " " + sh(SISSO_PY, "-c", "import sys, numpy, sissopp.sklearn; print(numpy.__version__, sys.version.split()[0])")); assert V == PIN, V
    f = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]; a, b = f(f"{ROOT}/new_law_env/julia_Manifest.toml"), f(f"{sys.prefix}/julia_env/Manifest.toml"); assert a == b, ("Julia packages differ from the pinned ones", a, b); return V | dict(julia_manifest=a)
def run(block, shard, out):
    setup(); block = os.path.abspath(block); S = sorted(map(int, json.load(open(block.removesuffix(".npz") + "_sha256.json"))["sets"])); k, n = map(int, shard.split("/")); S = S[k::n]; assert S and all(870_000 <= s < 870_120 for s in S)
    V, drv, blk = versions(), hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], hashlib.sha256(open(block, "rb").read()).hexdigest()[:16]
    with ThreadPool(4) as P:
        while True:
            part = out + ".part"; R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r["driver"] == drv and r["block"] == blk for r in R), "rows of another version"
            F = R[0]["host_factor"] if R else cal(P); have = {(r["seed"], r["method"]) for r in R}; J = [[(m, block, s, F) for m in ms if (s, m) not in have] for s in S for ms in (("ours", "cand") if s % 2 else ("cand", "ours"), ("pysr",))]; print("host factor", round(F, 3), sum(map(len, J)), "runs", flush=True)
            def pair(js):
                for j in js: keep(job(*j))
            def keep(r):
                with LOCK: r |= dict(host=os.environ["HOST"], shard=shard, host_factor=F, code=CAND if r["method"] == "cand" else CODE[r["method"]], driver=drv, block=blk, versions=V); R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["seed"], r["method"], r["status"], r["secs"], r["peak_gb"], flush=True)  # no equation in the log: nobody reads results before the grading
            P.map(pair, J, chunksize=1); G = cal(P); R = [r | dict(host_factor_after=G) for r in R]; bad = abs(G / F - 1) > .2; dst = f"{out}.drift.{int(time.time())}" if bad else out
            open(dst, "w").write("".join(json.dumps(r) + "\n" for r in R)); os.remove(part); print("host factor after", round(G, 3), "DRIFT: the whole shard runs again" if bad else "DONE", flush=True)
            if not bad: return
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "one": one(*a)
    elif c == "run": run(*a)
    elif c == "commits": print(*CODE.values())
    elif c == "setup": setup(); print(json.dumps(versions()))
    else: print(json.dumps(versions(), indent=0))
