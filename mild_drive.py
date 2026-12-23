"""Copy of new_law_drive.py (synthesis, ad0d5b1f945c16ab) with ours, PySR, Operon and only the open development seeds of audit/family.py.  *_big: the same with a size limit of 120 instead of 30.
New-law test: all five methods on the same law on the same host.  Rules: notes/new_law_test_plan.md (grid-audit); every method runs its own code at a pinned commit, in its own worktree.
usage: bash new_law_env/setup.sh, then $NL/py/bin/python new_law_drive.py setup | versions | commits | run BLOCK.npz K/N OUT.jsonl | one METHOD BLOCK.npz SEED BUDGET(raw s)
BLOCK holds X and y only (SEED_X, SEED_y; checked against BLOCK_sha256.json).  Shard K/N = every N-th law.  HOST = name of this host; environment and worktrees: new_law_env/setup.sh, in $NL (/tmp/newlaw).
Time: 120 reference seconds of search x host factor F (median of 4 parallel `rand_like.py fair_term 109` / 20.3 s), before and after the shard; if they differ by more than 20% the rows are written as OUT.drift.N and the whole shard runs again, all methods.
secs = (search + everything up to the printed equation) / F; secs_start = start-up, imports, compiling (PySR: one warm-up fit), not counted.  4 processes, 1 thread each.  Memory: 8 GB resident per fit for every method (process tree, checked every .5 s; over it = oom).
A crash, an oom or a run over KILL reference seconds is written as that method's failure and never rerun; only missing rows are run when the command is repeated.
SISSO++: main fit (falls back to rung 1, then 0 on timeout / crash as in its frozen note) and the cross-validation that picks the dimension both count."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
NL = os.environ.get("NL", "/tmp/newlaw"); os.environ |= dict(JULIA_PKG_SERVER="", PYTHON_JULIAPKG_OFFLINE="yes", PYTHON_JULIAPKG_EXE=f"{NL}/julia/bin/julia", BMS_DIR=f"{NL}/bms"); SISSO_PY = f"{NL}/mamba/envs/sisso/bin/python"
import sys, json, time, hashlib, signal, resource, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
ROOT = os.path.dirname(os.path.abspath(__file__)); WT = f"{NL}/wt"; REF, BUDGET, KILL, GB = 20.3, 120, 200, 8
METHODS = tuple(os.environ.get("METHODS", "ours pysr operon pysr_big operon_big").split()); BIG = 120
CODE = dict(ours="a331ec8e55416e81169177b7ee5ca248ddc38194", pysr="656966a3dd016d9c3fb3ea99d4289abbabe91eae", operon="7a6c50a83d36558cf1af1452b605bffcb5f5ae1b", bms="0a840d228e24ff02333365697662ccecdfb0c66c",
            sissopp="bd3128217ec2d6048e733c8714ab1e35d4359389", host="b3ada3167ea2cc996b2cea248d161fef34eec10d")  # host: rand_like.py, the reference job
def sh(*a, **k): return subprocess.run(a, check=True, stdout=subprocess.PIPE, text=True, **k).stdout.strip()
def setup():
    for m, c in ((m, CODE[m]) for m in ("ours", "pysr", "operon", "host")):
        if not os.path.exists(f"{WT}/{m}"): sh("git", "-C", ROOT, "worktree", "add", "--detach", f"{WT}/{m}", c)
        assert sh("git", "-C", f"{WT}/{m}", "rev-parse", "HEAD").startswith(c) and not sh("git", "-C", f"{WT}/{m}", "status", "--porcelain", "-uno"), m
sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest()
def data(block, s): Z = np.load(block); X, y = Z[f"{s}_X"], Z[f"{s}_y"]; assert sha(X, y) == json.load(open(block.removesuffix(".npz") + "_sha256.json"))[str(s)]; return X, y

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
def pysr(size=30):
    import grid_pysr as P, pysr as Q; fit0, keep = Q.PySRRegressor.fit, []
    def kept(self, *a, **k): self.maxsize = size; keep.append(self); return fit0(self, *a, **k)
    Q.PySRRegressor.fit = kept; P.warm()
    def fit(X, y, seed, B): P.R.BUDGET = B; _, front, best = P.fitp(X, y, seed, "pysr"); return dict(expr=best, mse_train=err(keep[-1].predict(X), y), front=front)
    return fit
def operon(size=30):
    import rand_base as rb, pyoperon.sklearn as ps; keep = []
    class Keep(ps.SymbolicRegressor):
        def fit(self, X, y): self.max_length = size; keep.append(self); return super().fit(X, y)
    ps.SymbolicRegressor = Keep
    def fit(X, y, seed, B):
        rb.BUDGET = round(B); rb.operon(X, y, seed); o = keep[-1]; assert o.model_selection_criterion == "minimum_description_length"; st = o.stats_; s = lambda m: o.get_model_string(m["tree"], 17)
        front = [dict(expr=s(m), length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m["bayesian_information_criterion"]), mdl=float(m["minimum_description_length"])) for m in o.pareto_front_]
        return dict(expr=o.get_model_string(o.model_, 17), mse_train=err(o.predict(X), y), front=front, generations=st["generations"])
    return fit
BMS_SET = {1: (10, None), 2: (10, None), 3: (3, None), 4: (8, None)}  # inputs -> (constants, prior file in BMS's Prior/; None = the package's own choice for that pair).  As in the grid; with 3 inputs the auditor's test on 30 old cases gave 14 right with 3 constants, 12 with 8
def pysr_big(): return pysr(BIG)
def operon_big(): return operon(BIG)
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
    t0 = time.time(); os.chdir(f"{WT}/{m.removesuffix('_big')}"); sys.path[0] = os.getcwd(); X, y = data(block, s); f = globals()[m](); t = time.time(); r = f(X, y, int(s), float(B)); print("ROW " + json.dumps(dict(secs_raw=time.time() - t, secs_start=t - t0) | r))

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
            time.sleep(.5); peak = max(peak, tree_rss(p.pid)); why = "oom" if peak > GB else "timeout" if time.time() - t > (KILL + 300 * m.startswith("pysr")) * F else None  # pysr: start-up compiles
            if why: os.killpg(p.pid, signal.SIGKILL); p.wait()
        o.seek(0); e.seek(0); R = [l for l in o if l.startswith("ROW ")]; err = e.read()
    # adapter fault: our SISSO++ worker cannot fall back to rung 1 with 3 or more inputs
    st = why or ("ok" if p.returncode == 0 and R else "oom_host" if p.returncode == -9 else "adapter fault" if m == "sissopp" and "did not select enough" in err else "crash"); r = json.loads(R[-1][4:]) if st == "ok" else dict(expr=None, secs_raw=time.time() - t, secs_start=None, error=err[-600:])
    return dict(seed=int(s), method=m, status=st, secs=round(r["secs_raw"] / F, 2), rc=p.returncode, peak_gb=round(peak, 2)) | r
def cal(P):
    def run(_): t = time.time(); sh(sys.executable, "rand_like.py", "fair_term", "109", cwd=f"{WT}/host"); return (time.time() - t) / REF
    return float(np.median(P.map(run, range(4), chunksize=1)))
PIN = dict(numpy="2.5.3", scipy="1.18.1", sympy="1.14.0", pandas="3.0.5", pysr="2.7.3", juliacall="0.9.36", pyoperon="0.6.2", python="3.13.18")
def versions():  # equal to PIN, or the driver stops
    import importlib.metadata as M; V = {q: M.version(q) for q in PIN if q != "python"} | dict(python=sys.version.split()[0]); assert V == PIN, V
    f = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]; a, b = f(f"{ROOT}/new_law_env/julia_Manifest.toml"), f(f"{sys.prefix}/julia_env/Manifest.toml"); assert a == b, ("Julia packages differ from the pinned ones", a, b); return V | dict(julia_manifest=a)
def run(block, shard, out):
    setup(); block = os.path.abspath(block); S = sorted(map(int, json.load(open(block.removesuffix(".npz") + "_sha256.json")))); k, n = map(int, shard.split("/")); S = S[k::n]; assert all(810_000 <= s < 811_000 for s in S), "not the open development seeds of audit/family.py"
    V, drv, blk = versions(), hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], hashlib.sha256(open(block, "rb").read()).hexdigest()[:16]
    with ThreadPool(4) as P:
        while True:
            part = out + ".part"; R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r["driver"] == drv and r["block"] == blk for r in R), "rows of another version"
            F = R[0]["host_factor"] if R else cal(P); have = {(r["seed"], r["method"]) for r in R}; J = [(m, block, s, F) for s in S for m in METHODS if (s, m) not in have]; print("host factor", round(F, 3), len(J), "runs", flush=True)
            for r in P.imap_unordered(lambda j: job(*j), J, chunksize=1):
                r |= dict(host=os.environ["HOST"], shard=shard, host_factor=F, code=CODE[r["method"].removesuffix("_big")], driver=drv, block=blk, versions=V); R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["seed"], r["method"], r["status"], r["secs"], r["peak_gb"], flush=True)  # no equation in the log: nobody reads results before the grading
            G = cal(P); R = [r | dict(host_factor_after=G) for r in R]; bad = abs(G / F - 1) > .2; dst = f"{out}.drift.{int(time.time())}" if bad else out
            open(dst, "w").write("".join(json.dumps(r) + "\n" for r in R)); os.remove(part); print("host factor after", round(G, 3), "DRIFT: the whole shard runs again" if bad else "DONE", flush=True)
            if not bad: return
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "one": one(*a)
    elif c == "run": run(*a)
    elif c == "commits": print(*CODE.values())
    elif c == "setup": setup(); print(json.dumps(versions()))
    else: print(json.dumps(versions(), indent=0))
