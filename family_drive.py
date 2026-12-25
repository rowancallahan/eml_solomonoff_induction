"""Family test (notes/family_plan.md on grid-audit): ours, PySR and Operon on files that hold X and y only (audit/family_block.py export).  Made from new_law_drive.py (ad0d5b1f945c16ab).
usage: bash new_law_env/setup.sh, then $NL/py/bin/python family_drive.py setup | run TAG_qq.npz K/N OUT.jsonl      env: HOST, METHODS ("ours pysr operon pysr_big").  Size limits, chosen on development data (family_plan.md 0519bf4 on grid-audit): Operon 30; PySR 30 (pysr) and 120 (pysr_big), both count
The file must have the sha256 in TAG_sha256.json beside it; checked at the start and in every fit.  Seeds come from the file; no generator is imported and no error computed that needs the truth: mse_train = the package's own prediction on the training data.
Shard K/N = every N-th set of the file.  120 reference seconds of search x host factor F (4 parallel reference jobs, before and after; more than 20% apart: rows go to OUT.drift.T and the whole shard runs again).  secs = search up to the printed equation / F; start-up and compiling (secs_start) not counted.
4 processes, 1 thread each, 8 GB resident per fit.  A crash, an oom or a run over KILL is a failure of that method and never rerun; the same command after a stop runs only the missing rows."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS", "PYTHON_JULIACALL_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
NL = os.environ.get("NL", "/tmp/newlaw"); os.environ |= dict(JULIA_PKG_SERVER="", PYTHON_JULIAPKG_OFFLINE="yes", PYTHON_JULIAPKG_EXE=f"{NL}/julia/bin/julia")
import sys, json, time, hashlib, signal, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
ROOT = os.path.dirname(os.path.abspath(__file__)); WT = f"{NL}/wt"; REF, BUDGET, KILL, GB = 20.3, 120, 200, 8
METHODS = tuple(os.environ.get("METHODS", "ours pysr operon pysr_big").split()); SIZE = dict(pysr=30, operon=30, pysr_big=120); assert set(METHODS) <= {"ours", *SIZE}
CODE = dict(ours="a331ec8e55416e81169177b7ee5ca248ddc38194", pysr="656966a3dd016d9c3fb3ea99d4289abbabe91eae", operon="7a6c50a83d36558cf1af1452b605bffcb5f5ae1b", host="b3ada3167ea2cc996b2cea248d161fef34eec10d")  # host: rand_like.py, the reference job
def sh(*a, **k): return subprocess.run(a, check=True, stdout=subprocess.PIPE, text=True, **k).stdout.strip()
PATCH, PSHA = f"{ROOT}/notes/main_next3.patch", "cddf69f06966f71e"  # ours = a331ec8 + this patch, in a worktree of its own (NEXT), so that an earlier version is not touched
NEXT = f"ours_{PSHA[:8]}"; FILES = {'bench_unified.py': '693ac486db63446d', 'check_main_next.py': 'f267d2ecc823cb23', 'check_split.py': '0173f2d96e154f77', 'infer.py': '5e8f56a09b370a60', 'model.py': '7bf5d9371f612b32', 'near.py': 'f6c3188fc3f7f7c3', 'new_forms.py': '98968a720e712155', 'new_forms_report.py': '2b31d50127eb60f2', 'speed_bench.py': 'ef46a1357c78e6a4', 'tools_speed/rand_lite.py': 'fb40c9009e869da3', 'tools_speed/seeds.py': 'ee1478c2bf052cb7'}  # every file the patch changes or adds, after it
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def setup():
    assert sha(PATCH)[:16] == PSHA, "another patch"
    for m, c in CODE.items():
        d = f"{WT}/{NEXT if m == 'ours' else m}"
        if not os.path.exists(d): sh("git", "-C", ROOT, "worktree", "add", "--detach", d, c); m == "ours" and sh("git", "-C", d, "apply", "--index", PATCH)
        assert sh("git", "-C", d, "rev-parse", "HEAD").startswith(c), m; changed = sh("git", "-C", d, "diff", "HEAD", "--name-only").split(); assert {f: sha(f"{d}/{f}")[:16] for f in changed} == (FILES if m == "ours" else {}), (m, changed)
def check(block): h = sha(block); assert json.load(open(block.rsplit("_", 1)[0] + "_sha256.json"))[os.path.basename(block)]["file"] == h, "not the exported file"; return h
def data(block, s): check(block); Z = np.load(block); return Z[f"{s}_X"], Z[f"{s}_y"]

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
        d = U.fit(X, y, "normal", budget=.92 * B, seed=seed, max_gb=GB)[1]; st, K, p = d["st"], len(d["st"].trees), X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", real=True, positive=bool(X.min() > 0) or None); it = iter(st.v[1 + K:])
        F = lambda v: sp.Float(float(v), 17); e = F(st.v[0]) + sum(F(b) * sym(t, xs, it) for b, t in zip(st.v[1:], st.trees)); e = sp.exp(e) if st.top else e
        q = np.broadcast_to(sp.lambdify(xs, e, "numpy")(*X.T), len(y)); mu = U.pred(st, X); assert np.allclose(q, mu, rtol=1e-6, atol=1e-6 * np.abs(mu).max()), "printed equation is not the model's"
        return dict(expr=str(e), mse_train=err(mu, y), noise=d["noise"], intercept=bool(d["st"] is d["st0"]), n_scored=d["n_scored"])
    return fit
def pysr(size=SIZE["pysr"]):
    import grid_pysr as P, pysr as Q; fit0, keep = Q.PySRRegressor.fit, []
    def kept(self, *a, **k): self.maxsize = size; keep.append(self); return fit0(self, *a, **k)
    Q.PySRRegressor.fit = kept; P.warm()
    def fit(X, y, seed, B): P.R.BUDGET = B; _, front, best = P.fitp(X, y, seed, "pysr"); return dict(expr=best, mse_train=err(keep[-1].predict(X), y), front=front)
    return fit
def operon(size=SIZE["operon"]):
    import rand_base as rb, pyoperon.sklearn as ps; keep = []
    class Keep(ps.SymbolicRegressor):
        def fit(self, X, y): self.max_length = size; keep.append(self); return super().fit(X, y)
    ps.SymbolicRegressor = Keep
    def fit(X, y, seed, B):
        rb.BUDGET = round(B); rb.operon(X, y, seed); o = keep[-1]; assert o.model_selection_criterion == "minimum_description_length"; st = o.stats_; s = lambda m: o.get_model_string(m["tree"], 17)
        front = [dict(expr=s(m), length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m["bayesian_information_criterion"]), mdl=float(m["minimum_description_length"])) for m in o.pareto_front_]
        return dict(expr=o.get_model_string(o.model_, 17), mse_train=err(o.predict(X), y), front=front, generations=st["generations"])
    return fit
def pysr_big(): return pysr(SIZE["pysr_big"])
def one(m, block, s, B):
    t0 = time.time(); os.chdir(f"{WT}/{NEXT if m == 'ours' else m.removesuffix('_big')}"); sys.path[0] = os.getcwd(); X, y = data(block, s); f = globals()[m](); t = time.time(); r = f(X, y, int(s), float(B)); print("ROW " + json.dumps(dict(secs_raw=time.time() - t, secs_start=t - t0) | r))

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
    st = why or ("ok" if p.returncode == 0 and R else "oom_host" if p.returncode == -9 else "crash"); r = json.loads(R[-1][4:]) if st == "ok" else dict(expr=None, secs_raw=time.time() - t, secs_start=None, error=err[-600:])
    return dict(seed=int(s), method=m, status=st, secs=round(r["secs_raw"] / F, 2), rc=p.returncode, peak_gb=round(peak, 2)) | r
def cal(P):
    def run(_): t = time.time(); sh(sys.executable, "rand_like.py", "fair_term", "109", cwd=f"{WT}/host"); return (time.time() - t) / REF
    return float(np.median(P.map(run, range(4), chunksize=1)))
PIN = dict(numpy="2.5.3", scipy="1.18.1", sympy="1.14.0", pandas="3.0.5", pysr="2.7.3", juliacall="0.9.36", pyoperon="0.6.2", python="3.13.18")
def versions():  # equal to PIN, or the driver stops
    import importlib.metadata as M; V = {q: M.version(q) for q in PIN if q != "python"} | dict(python=sys.version.split()[0]); assert V == PIN, V
    f = lambda p: sha(p)[:16]; a, b = f(f"{ROOT}/new_law_env/julia_Manifest.toml"), f(f"{sys.prefix}/julia_env/Manifest.toml"); assert a == b, ("Julia packages differ from the pinned ones", a, b); return V | dict(julia_manifest=a)
def run(block, shard, out):
    setup(); block = os.path.abspath(block); check(block); S = sorted({int(k.split("_")[0]) for k in np.load(block).files}); k, n = map(int, shard.split("/")); S = S[k::n]; assert S and max(S) < 900_000
    V, drv, blk = versions(), sha(__file__)[:16], sha(block)[:16]
    with ThreadPool(4) as P:
        while True:
            part = out + ".part"; R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r["driver"] == drv and r["block"] == blk for r in R), "rows of another version"
            F = R[0]["host_factor"] if R else cal(P); have = {(r["seed"], r["method"]) for r in R}; J = [(m, block, s, F) for s in S for m in METHODS if (s, m) not in have]; print("host factor", round(F, 3), len(J), "runs", flush=True)
            for r in P.imap_unordered(lambda j: job(*j), J, chunksize=1):
                r |= dict(file=os.path.basename(block), size=SIZE.get(r["method"]), host=os.environ["HOST"], shard=shard, host_factor=F, code=CODE[r["method"].removesuffix("_big")] + f"+main_next3:{PSHA}" * (r["method"] == "ours"), driver=drv, block=blk, versions=V); R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["seed"], r["method"], r["status"], r["secs"], r["peak_gb"], flush=True)  # no equation in the log: nobody reads results before the grading
            G = cal(P); R = [r | dict(host_factor_after=G) for r in R]; bad = abs(G / F - 1) > .2; dst = f"{out}.drift.{int(time.time())}" if bad else out
            open(dst, "w").write("".join(json.dumps(r) + "\n" for r in R)); os.remove(part); print("host factor after", round(G, 3), "DRIFT: the whole shard runs again" if bad else "DONE", flush=True)
            if not bad: return
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "one": one(*a)
    elif c == "run": run(*a)
    elif c == "setup": setup(); print(json.dumps(versions()))
