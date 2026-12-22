"""The full grid of one code version: every suite of grid_combined.py + SRBench (both noise levels) + core_poly 720,108-720,215 + breadth + p = 1000, split over hosts, resumable.
usage: WT=dir CODE=sha TAG=name [BUDGET=120] python grid_all.py setup | list [N] | smoke [SUITE ...] | k/n [SUITE ...]     (host k of n; start the same line again to resume)
setup: worktrees WT/{new,comb,core,breadth,speed,v2} (benchmark branches with the model files of CODE), downloads the real and SRBench files, loads every one.  setup needs ~1.5 GB of disk.
Rows: results/grid_TAG_all_k.jsonl; a job found in any results/grid_TAG_all_*.jsonl is not run again, so a dead host's file can be handed to another host.
Protocol = grid_combined.py: F = median wall of 4 parallel `rand_like.py fair_term 109` / 20.3 s; fit budget .92 x BUDGET x F raw seconds, 4 processes, 1 thread, max_gb 8, address space 9 GB; secs = raw / F, start-up and scoring excluded.
eq, eq.exact, eq.solved, eq.mse_in ... = the answer (our column, fixed before the run); eq_ic ... = the same after the intercept test (icept.py; side number).  NAME.v: all digits; NAME.trees, NAME.top: the structure.
constants = the answer's v (all digits), fits[noise].v the same per noise model.  A non-finite prediction gives error 1 and nonfinite_* = true.
breadth (branch breadth, method v2: not told the noise family) uses seeds 960,000-960,095, the one approved exception to "no seeds >= 900,000".  bigp = p 1000 (branch speed, p1000.py), always at 600 s."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, glob, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
import icept  # loaded here: the workers change sys.path
import grid_combined as V
ROOT, WT, CODE, TAG, BUDGET = V.ROOT, os.path.abspath(os.environ["WT"]), os.environ["CODE"], os.environ["TAG"], int(os.environ.get("BUDGET", 120))
FILES = ["model.py", "infer.py", "graph_eml.py", "bench_unified.py", "bench_suites.py"]
REF = dict(new="968ffe2", comb="343ced2", core="d2bd55c", breadth="212ee76", speed="5568622", v2="b3ada31")  # branches grid-mae, srbench, core-poly, breadth, speed, rand-bench-2, pinned so that every host has the same data code
DIR = dict(srbench="comb", core="core", breadth="breadth", bigp="speed"); ref = lambda s: 600 if s == "bigp" else BUDGET
OLD = "real odd autofe fair_term random linreg nguyen poisson new_forms wide classic".split(); ALL = OLD + ["srbench", "core", "breadth", "bigp"]

def tree():
    for n in REF:
        d = f"{WT}/{n}"
        if not os.path.exists(d): V.git(ROOT, "worktree", "add", "--detach", d, REF[n])
        if n != "v2": V.git(d, "checkout", CODE, "--", *FILES); assert V.git(d, "diff", CODE, "--", *FILES) == ""
def setup():
    tree(); V.git(f"{WT}/new", "checkout", "origin/paper-benchmarks", "--", "data/papers/uci"); real = [c for _, c, _ in jobs("real")]
    code = f"""import os, json, urllib.request as W, data_papers as DP, run_real as R
real = {real}; ids = {{f"openml/{{r.data_id}}.arff" for r in DP.CTR.itertuples() if "ctr23_" + r.name in real}} | {{f"pmlb/{{c[5:]}}/{{c[5:]}}.tsv.gz" for c in real if c[:5] == "pmlb_"}}
for f in sorted(ids):
    p = f"{{DP.D}}/{{f}}"; os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or W.urlretrieve(DP.URL[f], p)
m = json.load(open(f"{{DP.D}}/manifest.json"))["files"]; assert all(DP.sha(f"{{DP.D}}/{{f}}") == m[f] for f in ids)
for c in real: R.split(*DP.load(c)[:2])
print(len(real), "real sets load")"""
    subprocess.run([sys.executable, "-c", code], cwd=f"{WT}/new", check=True)
    subprocess.run([sys.executable, "-c", "import srbench as S; S.NAMES = S.SUBSET; S.fetch(); [S.load(n, 0., 0) for n in S.SUBSET]; print(len(S.SUBSET), 'SRBench problems load')"], cwd=f"{WT}/comb", check=True)

def jobs(s):  # -> [(suite, case, seed)]
    if s == "srbench": n = subprocess.check_output([sys.executable, "-c", "import srbench as S; print(*S.SUBSET)"], cwd=f"{WT}/comb", text=True).split(); assert len(n) == 54; return [(s, f"{c}@{z}", 0) for z in (0., .01) for c in n]
    if s == "core": return [(s, "core", k) for k in range(720_108, 720_216)]
    if s == "breadth": i = subprocess.check_output([sys.executable, "-c", "import breadth_eqs as E; print(*E.IDS)"], cwd=f"{WT}/breadth", text=True).split(); return [(s, c, 960_000 + 2 * j + h) for h in (0, 1) for j, c in enumerate(i)]
    if s == "bigp": return [(s, f"n{n}", 760_000 + k) for n in (100, 200) for k in range(10)]
    os.environ["WT"] = WT; return V.jobs(s)

def one(s, c, k, B):  # cwd = the suite's worktree; prints ROW lines, later ones extend earlier ones
    sys.path[0] = os.getcwd(); import icept as IC, bench_unified as U, bench_suites as BS, graph_eml as G; assert all(m.__file__.startswith(os.getcwd() + "/") for m in (U, BS, G)); fit = U.fit; row = lambda d: print("ROW " + json.dumps(d, default=lambda o: o.item()), flush=True)
    fits, fit1, last, A = [], U.fit1, {}, {}
    def keep(*a, **kw): fits.append(fit1(*a, **kw)); return fits[-1]
    def rec(X, y, nz, **kw):  # the same record for every suite
        U.fit1 = keep; t = time.time(); g, d = fit(X, y, nz, **kw | dict(max_gb=8)); raw = time.time() - t; assert len(fits) == 1 + (y.min() > 0 and nz != "poisson")
        F = {r["noise"]: dict(logZ=r["logZ"], lp=r["st"].lp, mass=r["mass"], size=sum(len(G.nodes(e)) for e in r["st"].trees) + len(r["st"].trees) + r["st"].top, secs_raw=r["secs"], expanded=r["expanded"], sweeps=r["sweeps"], n_scored=r["n_scored"], key=U.key(r["st"]), v=r["st"].v.tolist()) for r in fits}
        A["eq"] = d.get("st0", d["st"]); last.update(IC.fields(A, X.shape[1]), secs=raw, key=U.key(d["st"]), constants=A["eq"].v.tolist(), lp=d["st"].lp, rule_noise=d["noise"], fits=F); row(last)  # the fit is safe before the intercept test runs
        A.update(IC.answers(d)); last.update(IC.fields(A, X.shape[1])); row(last); return g, d
    if s == "core": import core_poly as C
    if s == "core":  # eq.exact = the verdict of core_poly.one; a dropped intercept is wrong when the truth has one
        import sympy as sp; U.fit = rec; D = C.data(k); xs, T = C.symbols(D["X"]), {frozenset(m.items()) for m in D["M"]}; pts = [(D["Xt"], D["ft"]), (D["Xe"], D["fe"])]; C.one("v2", k, B); row(dict(secs=last["secs"]))  # the fit alone: core_poly.one also counts the intercept test
        def judge(q, dropped):
            it = iter(q.v[1 + len(q.trees):]); e = sp.Float(q.v[0]) + sum(sp.Float(b) * BS.sym(t, xs, it) for b, t in zip(q.v[1:], q.trees)); e = sp.exp(e) if q.top else e; mono = C.expand(e, xs, D["Xt"], D["ft"])
            return dict(exact=bool((mono is not None and set(mono) == T or C.refit(e, xs, D["Xt"], D["ft"], len(T))[0]) and not (dropped and abs(D["a"]) > 1e-6 * np.abs(D["ft"]).max()))) | IC.errors(q, pts, np.median(D["y"]))
        return row(IC.grades(A, judge))
    if s in OLD: return V.one(s, c, k, B, "main")
    if s == "breadth": import breadth_run as R; U.fit = rec; assert R.E.data(c, k % 2)[4]["seed"] == k; last_d = {}; keep_fit = U.fit; U.fit = lambda *a, **kw: last_d.setdefault("r", keep_fit(*a, **kw)); R.one("v2", c, k % 2, B); X, y, pi, pe, _ = R.E.data(c, k % 2); return row(last | IC.grades(A, lambda q, dropped: dict(exact=IC.check(last_d["r"][1], q, *pi, 1e-6, dropped)[0]) | IC.errors(q, [pi, pe], np.median(y))))  # not told the noise family; last again: breadth_run cuts the key
    if s == "bigp":
        sys.path.append("tools_speed"); import p1000 as P; n, t = int(c[1:]), k - 760_000; assert f"{t} {n} {P.sha(t, n)}" in open("results/speed/bigp/p1000_data.sha256").read().splitlines()
        X, y, Xt, _, ft, truth = P.data(t, n); _, d = rec(X, y, "normal", budget=B); mu = U.pred(d["st"], Xt); med = np.median(y); bad = not np.isfinite(mu).all(); mu = np.full(len(ft), med) if bad else mu
        return row(dict(p=1000, n=n, truth=truth, expr=BS.equation(d["st"], 1000), exact=bool(U.check(d, Xt, ft, 1e-6)[0]), nonfinite_in=bad, mse_in=((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean(), mae_in=np.abs(mu - ft).mean() / np.abs(med - ft).mean()) | IC.grades(A, lambda q, dropped: dict(exact=IC.check(d, q, Xt, ft, 1e-6, dropped)[0]) | IC.errors(q, [(Xt, ft)], med)))
    import sympy as sp, srbench as S; name, z = c.split("@"); X, y, Xt, yt, ft, truth, sy = S.load(name, float(z), 0); _, d = rec(X, y, "normal", budget=B); st = d["st"]; med = np.median(y)
    eq = BS.equation(st, X.shape[1]); model = sp.sympify(eq, locals={f"x{j + 1}": v for j, v in enumerate(sy)}); mu = np.asarray(U.pred(st, Xt), float); bad = not np.isfinite(mu).all(); mu = np.full(len(ft), med) if bad else mu
    row(dict(p=len(sy), noise_level=float(z), expr=eq, model=str(model), truth=str(truth), r2_test=S.r2(yt, mu), r2_clean=S.r2(ft, mu), nonfinite_in=bad, mse_in=((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean(), mae_in=np.abs(mu - ft).mean() / np.abs(med - ft).mean()))
    def judge(q, dropped): a, b = S.solved(truth, sp.sympify(BS.equation(q, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(sy)})); return dict(solved=bool(a), solved_clean=bool(b), exact=bool(a), check=IC.check(d, q, Xt, ft, 1e-6, dropped)[0]) | IC.errors(q, [(Xt, ft)], med)
    g = IC.grades(A, judge); row(g | dict(solved=g["eq.solved"], solved_clean=g["eq.solved_clean"], exact=g["eq.exact"]))  # exact = SRBench's own check, no answer in time = no; solved_clean: after float hygiene

def go(a):
    s, c, k, F = a; t = time.time(); out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+"); T = ref(s); B = .92 * T * F
    p = subprocess.Popen(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {int(1.5 * T * F) + 420} "$@"', "_", sys.executable, os.path.abspath(__file__), "one", s, c, str(k), str(B)], cwd=f"{WT}/{DIR.get(s, 'new')}", stdout=out, stderr=err, env=os.environ | dict(WT=WT))
    _, w, ru = os.wait4(p.pid, 0); rc = p.returncode = os.waitstatus_to_exitcode(w); out.seek(0); err.seek(0); e = err.read(); res = {}
    for l in out.read().splitlines():
        if l.startswith(("ROW ", "{")): res |= json.loads(l.removeprefix("ROW "))
    bad = "timeout" if rc in (124, 137) and time.time() - t > 1.5 * T * F else "oom" if "MemoryError" in e or rc in (-9, 137) else f"crash {rc}: {e[-600:]}"; fit = "constants" in res
    res = dict(exact=False, expr="", key="") | res | dict(status="ok" if rc == 0 else f"check {bad}" if fit else bad, rss_mb=ru.ru_maxrss // 1024); res["exact"] = res.get("strict", res["exact"]); raw = res["secs"] if fit else time.time() - t  # check ...: the fit is there, its grading was cut
    return res | dict(suite=s, case=c, seed=k, method=TAG, budget=T, code=CODE, secs=round(raw / F, 1), secs_raw=round(raw, 1), wall=round(time.time() - t, 1), host_factor=round(F, 3))

ident = lambda r: (r["suite"], r["case"], r["seed"])
def done(): R = [json.loads(l) for f in glob.glob(f"{ROOT}/results/grid_{TAG}_all_*.jsonl") for l in open(f)]; assert all(r["code"] == CODE and r["budget"] == ref(r["suite"]) for r in R), "rows of another version"; return {ident(r) for r in R}
def run(J, path):
    with ThreadPool(4) as P, open(path, "a") as f:
        F = V.cal(P); print("host factor", round(F, 3), len(J), "runs", flush=True)
        for r in P.imap_unordered(go, [(*j, F) for j in J]): f.write(json.dumps(r) + "\n"); f.flush(); print(*ident(r), r["status"][:80], r["exact"], r["secs"], r["wall"], r["rss_mb"], flush=True)

if __name__ == "__main__":
    a = sys.argv[1]; os.environ["WT"] = WT
    if a == "one": one(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])); sys.exit()
    if a == "setup": setup(); sys.exit()
    tree(); J = [j for s in (sys.argv[2:] if a != "list" else ()) or ALL for j in jobs(s)]; assert len(set(J)) == len(J) and all(k < 900_000 or s == "breadth" and 960_000 <= k < 960_200 for s, _, k in J), "seeds >= 900,000 are off limits, except breadth's 960,000-960,199"
    if a == "list":
        n = {s: sum(j[0] == s for j in J) for s in ALL}; print(n, len(J), "jobs"); h = int(sys.argv[2]) if len(sys.argv) > 2 else 7
        for m in (17, 49): print(f"{m} s per run on average, host factor 1.5, 3 s for start-up and scoring: {len(J) * (m * 1.5 + 3) / 4 / h / 60:.0f} min on {h} hosts")
    elif a == "smoke": run([next(j for j in J if j[0] == s) for s in dict.fromkeys(j[0] for j in J)], f"{ROOT}/results/grid_{TAG}_smoke.jsonl")
    else: k, n = map(int, a.split("/")); assert 0 <= k < n; D = done(); run([j for j in J[k::n] if j not in D], f"{ROOT}/results/grid_{TAG}_all_{k}.jsonl"); print("ALL DONE", flush=True)
