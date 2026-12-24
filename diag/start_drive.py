"""Test of notes/start_fix.patch (rules: notes/start_fix.md).  Three versions: old = a331ec8, next = main-next (a331ec8 + main_next.patch), fix = main-next + start_fix.patch.  From grid-audit's audit/sine_drive.py.
usage: HOST=.. NL=dir python diag/start_drive.py setup | run main|vasst K/N OUT.jsonl | check OUT.jsonl main|vasst K/N
main: 200 laws at 1,800 rows (old, next, fix), 200 laws with sin / cos at 300 rows (next, fix), 400 family sets (next, fix); limit 120 reference seconds.  vasst: its 90 raw sets (old, next, fix), limit 200, only after main is graded.  dry: 4 sets outside the test at 20 s, to try a host.
The versions of one set run one after the other in one slot, the order rotating.  2 slots, 1 thread and at most 8 GB per fit.  Host factor F before and after; a change over 20%: the part is kept as OUT.drift.T and runs again.  A crash, an oom or an overrun is that version's failure, never rerun.  No equation and no score in the log."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, shutil, hashlib, signal, subprocess, tempfile, threading, numpy as np; from multiprocessing.pool import ThreadPool
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NL = os.environ["NL"]; REF, GB, SLOTS, LOCK = 20.3, 8, 2, threading.Lock(); LIMIT = dict(main=120, vasst=200, dry=20)
BASE, SYN, AUD, HOSTJOB = "a331ec8e55416e81169177b7ee5ca248ddc38194", "2795a7fcd269936bbe9733b8308b634af5335a28", "fe7d0cb2054a6b790a4a33531bc37cbba112750f", "b3ada3167ea2cc996b2cea248d161fef34eec10d"
CODE = dict(old=("04326360eb2dd39d1663e85e8dd1eff46bdba79e280193aea0a808d6ff71c2d0", "223c3c20892c515e208abe61ea7d883aa9bb9c1d1cc5b7cb564d58ac469e859f"), next=("2721ab4223848235fe5b45706ec845fb9b0d57b70c883c450d174b3f22eefbd4", "7bf5d9371f612b32bf5991ea3a56100d38847f1a5d44f49657263b92204eba89"), fix=("68fd970a2eeea0b26ba9325b448cc2f5e66f253d6f3d7500565c7137f24608f9", "7bf5d9371f612b32bf5991ea3a56100d38847f1a5d44f49657263b92204eba89"))
FAMILY = "33412b388eeb2c0838bbbb88b04baaaef4960a5e1791780aa7f5a55a60db9415"; PIN = {"numpy": "2.5.3", "scipy": "1.18.1", "sympy": "1.14.0", "scikit-learn": "1.10.0"}; J = json.load(open(f"{HERE}/data_start/sets.json"))
ARMS = dict(n1800=("old", "next", "fix"), sin200=("next", "fix"), fam400=("next", "fix"), vasst=("old", "next", "fix"), dry=("old", "next", "fix"))
DRY = [("dry", 0), ("dry", 1), ("fam400", 810_999), ("vasst", 0)]  # no set of the test; the first three have y <= 0: at 1,800 rows, with sin / cos at 300 rows, family
def sh(*a, **k): return subprocess.run(a, check=True, stdout=subprocess.PIPE, **k).stdout
fsha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
def setup():
    os.makedirs(NL, exist_ok=True); git = ("git", "-C", HERE)
    for m in CODE:
        d = f"{NL}/{m}"
        if not os.path.exists(d):
            shutil.rmtree(d + ".tmp", ignore_errors=True); os.makedirs(d + ".tmp"); sh("tar", "x", "-C", d + ".tmp", input=sh(*git, "archive", BASE)); sh("git", "init", "-q", ".", cwd=d + ".tmp")
            if m != "old": sh("git", "apply", "-", cwd=d + ".tmp", input=sh(*git, "show", f"{SYN}:notes/main_next.patch"))
            if m == "fix": sh("git", "apply", f"{HERE}/notes/start_fix.patch", cwd=d + ".tmp")
            os.rename(d + ".tmp", d)
        assert (fsha(f"{d}/infer.py"), fsha(f"{d}/model.py")) == CODE[m], (m, "not the version under test")
    if not os.path.exists(f"{NL}/host"): os.makedirs(f"{NL}/host"); sh("tar", "x", "-C", f"{NL}/host", input=sh(*git, "archive", HOSTJOB))
    os.makedirs(f"{NL}/aud", exist_ok=True)
    if not os.path.exists(f := f"{NL}/aud/family.py"): open(f + ".tmp", "wb").write(sh(*git, "show", f"{AUD}:audit/family.py")); os.rename(f + ".tmp", f)
    assert fsha(f) == FAMILY, "not the audit's generator"
    assert all(fsha(f"{HERE}/data_start/{b}.npz") == J["file"][b] for b in ("n1800", "sin200", "vasst", "dry"))
def data(b, s):
    if b == "fam400": sys.path.append(f"{NL}/aud"); import family as F; q = F.draw(int(s)); X, y = q["X"], q["y"]
    elif b in ("time1800", "time300"):  # the closed laws of the time patch: whole, or their first 300 rows
        Z = np.load(f"{NL}/time200.npz"); X, y = Z[f"{s}_X"], Z[f"{s}_y"]; assert len(y) == 1800 and hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in (X, y))).hexdigest() == json.load(open(f"{NL}/time200_sha256.json"))["sets"][str(s)]; n = int(b[4:]); return X[:n], y[:n]
    else: Z = np.load(f"{HERE}/data_start/{b}.npz"); X, y = Z[f"{s}_X"], Z[f"{s}_y"]
    assert hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in (X, y))).hexdigest() == J["sets"][b][str(s)]; return X, y
def sym(e, xs, th):  # every digit of the constants
    import sympy as sp
    if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
    if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(float(next(th)), 17); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
    a = [sym(c, xs, th) for c in e[1:]]
    return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul, sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
def one(m, b, s, B):
    t0 = time.time(); d = f"{NL}/{m}"; sys.path[0] = d; import sympy as sp, infer as I, bench_unified as U; assert I.__file__ == f"{d}/infer.py" and U.__file__ == f"{d}/bench_unified.py"; X, y = data(b, s); log, scans = [], []
    def peel(m_, st, *a, _g=I.peel, **k): log.append(dict(noise=m_.noise, left=round(m_.t_end - time.time(), 1), first=st, end=m_.t_end, starts=[], scan=0.)); return _g(m_, st, *a, **k)
    def climb(P, st, *a, _g=I.Peel.climb, **k): t, L = time.time(), log[-1]; mine = P.m.t_end - t; r = _g(P, st, *a, **k); L["starts"].append(("scan" if any(st is q for q in scans) else "first" if st is L["first"] else "other", round(L["end"] - t, 1), round(time.time() - t, 1), len(st.trees), sum(len(th) for _, th in st.items()), round(float(st.lp), 1), round(float(r.lp), 1), round(mine, 1))); return r
    def pursue(P, *a, _g=getattr(I.Peel, "pursue", None), **k): t = time.time(); r = _g(P, *a, **k); log[-1]["scan"] += time.time() - t; scans.append(r); return r
    I.peel, I.Peel.climb = peel, climb
    if hasattr(I.Peel, "pursue"): I.Peel.pursue = pursue  # only watches: which start, seconds left when it began, seconds it took, roots, constants, score before and after, seconds left in its own part
    t = time.time(); r = U.fit(X, y, "normal", budget=B, seed=0 if b == "vasst" else int(s), max_gb=GB)[1]; secs = time.time() - t; st, K, p = r["st"], len(r["st"].trees), X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", real=True, positive=bool(X.min() > 0) or None); it = iter(st.v[1 + K:])
    F = lambda v: sp.Float(float(v), 17); e = F(st.v[0]) + sum(F(c) * sym(q, xs, it) for c, q in zip(st.v[1:], st.trees)); e = sp.exp(e) if st.top else e
    q = np.broadcast_to(sp.lambdify(xs, e, "numpy")(*X.T), len(y)); mu = U.pred(st, X); assert np.allclose(q, mu, rtol=1e-6, atol=1e-6 * np.abs(mu).max()), "printed equation is not the model's"
    print("ROW " + json.dumps(dict(secs_raw=secs, secs_start=t - t0, expr=str(e), mse_train=float(np.mean((mu - y) ** 2)), lp=float(st.lp), noise=r["noise"], n_scored=r["n_scored"], N=len(y), p=p, budget=B, scan=round(sum(L["scan"] for L in log), 2), peels=[dict(noise=L["noise"], left=L["left"], scan=round(L["scan"], 1), n=len(L["starts"]), starts=L["starts"][:12], none_begun=bool(not L["starts"] or L["starts"][0][1] <= 0), first_alone=bool(L["starts"] and 0 < L["starts"][0][1] <= L["starts"][0][2])) for L in log])))
def tree_rss(pid):  # GB of the process and its descendants
    P = {a: (b, c) for a, b, c in (map(int, l.split()) for l in sh("ps", "-eo", "pid=,ppid=,rss=").decode().splitlines())}; T, n = {pid}, 0
    while len(T) > n: n = len(T); T |= {a for a, (b, _) in P.items() if b in T}
    return sum(P[a][1] for a in T if a in P) / 2 ** 20
def job(m, b, s, F, lim):
    with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
        t = time.time(); p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "one", m, b, str(s), str((.92 if lim == 120 else 1) * lim * F)], stdout=o, stderr=e, start_new_session=True); peak, why = 0, None
        while p.poll() is None:
            time.sleep(.5); peak = max(peak, tree_rss(p.pid)); why = "oom" if peak > GB else "timeout" if time.time() - t > 1.7 * lim * F else None
            if why: os.killpg(p.pid, signal.SIGKILL); p.wait()
        o.seek(0); e.seek(0); R = [l for l in o if l.startswith("ROW ")]; err = e.read()
    st = why or ("ok" if p.returncode == 0 and R else "oom_host" if p.returncode == -9 else "crash"); r = json.loads(R[-1][4:]) if st == "ok" else dict(expr=None, secs_raw=time.time() - t, error=err[-600:]); return dict(block=b, seed=int(s), method=m, status=st, secs=round(r["secs_raw"] / F, 2), rc=p.returncode, peak_gb=round(peak, 2)) | r
def cal(P):  # as many at once as fits
    def go(_): t = time.time(); sh(sys.executable, "rand_like.py", "fair_term", "109", cwd=f"{NL}/host"); return (time.time() - t) / REF
    return float(np.median(P.map(go, range(4), chunksize=1)))
def todo(what, shard):  # [(block, seed, versions in their order)]
    k, n = map(int, shard.split("/")); assert 0 <= k < n; L = [(b, s) for b in dict(main=("n1800", "sin200", "fam400"), vasst=("vasst",), dry=())[what] for s in J["seeds"][b]] + DRY * (what == "dry"); o = lambda i, A: A[i % len(A):] + A[:i % len(A)]; return [(b, s, o(i, ARMS[b])) for i, (b, s) in enumerate(L)][k::n]
def sound(R):  # a fault of the driver hits all versions alike and would not show in a comparison
    bad = [(r["block"], r["seed"], r["method"], r["status"], r.get("error", "")[-200:]) for r in R if r["status"] != "ok"]; sets = {(r["block"], r["seed"]) for r in R} - {(r["block"], r["seed"]) for r in R if r["status"] == "ok"}; assert len(bad) <= .05 * len(R) and not sets, ("STOP: over 5% of the rows not ok, or a set without any good row", bad[:3], len(bad), sorted(sets)[:5])
def check(out, what, shard): R = [json.loads(l) for l in open(out)]; want = sorted((b, s, m) for b, s, A in todo(what, shard) for m in A); assert sorted((r["block"], r["seed"], r["method"]) for r in R) == want, "rows missing or double"; sound(R); print("ROWS COMPLETE", len(R), "of", len(want), "| not ok:", sum(r["status"] != "ok" for r in R), flush=True)
def run(what, shard, out):
    import importlib.metadata as I; V = {q: I.version(q) for q in PIN}; assert V == PIN, V; setup(); drv = fsha(os.path.abspath(__file__))[:16]; T = todo(what, shard)
    with ThreadPool(SLOTS) as P:
        while True:
            part = out + ".part"; R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r["driver"] == drv and r["shard"] == shard and r["host"] == os.environ["HOST"] for r in R), "rows of another version, part or host"
            F = R[0]["host_factor"] if R else cal(P); have = {(r["block"], r["seed"], r["method"]) for r in R}; print("host factor", round(F, 3), "|", sum(len(A) for *_, A in T) - len(have), "fits to do", flush=True)
            def go(j):
                b, s, A = j
                for m in A:
                    if (b, s, m) in have: continue
                    r = job(m, b, s, F, LIMIT[what]) | dict(host=os.environ["HOST"], shard=shard, host_factor=F, limit=LIMIT[what], code=[c[:16] for c in CODE[m]], driver=drv, versions=V)
                    with LOCK: R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(b, s, m, r["status"], r["secs"], r["peak_gb"], flush=True)
            P.map(go, T, chunksize=1); G = cal(P); bad = abs(G / F - 1) > .2; dst = f"{out}.drift.{int(time.time())}" if bad else out; open(dst, "w").write("".join(json.dumps(r | dict(host_factor_after=G)) + "\n" for r in R)); os.remove(part); print("host factor after", round(G, 3), "DRIFT: the part runs again" if bad else "DONE", flush=True)
            if not bad: return check(out, what, shard)
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(one=lambda m, b, s, B: one(m, b, s, float(B)), run=run, check=check, setup=setup)[c](*a)
