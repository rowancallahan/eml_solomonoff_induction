"""grid_v2new.py (branch additive-regress, 6bc1d78) for the combined version d0c08b9, plus the suite `real`, hard limit 120 reference-host seconds.  usage: WT=dir python grid_v2new.py step1 | diag | SUITE[@SEED] ...   (CODE, TAG, NEW: another version)
WT/new = branch grid-mae with graph_eml.py and bench_unified.py of d0c08b9 (data: grid_mae.data, grid_v2.data); WT/v2 = the calibration code (rand-bench-2, graph_eml 7f6ec0d).
F = median wall of 4 parallel `rand_like.py fair_term 109` / 20.3 s, before each suite.  budget = .92 x 120 x F raw seconds, 4 processes, 1 thread, max_gb = 8, address space 9 GB.
secs = fit time / F (start-up and scoring excluded); a row with secs > 120 does not count as recovered at 120 s.  exact = the suite's check as in grid_v2.py / the v2 rows; MSE, MAE as speed's anytime.py.
step1 = the 65 rows the audit copied from v2 with 55-120 s.  diag = for each step-1 loss: the whole budget on v2's noise model only, and no budget."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
import icept  # loaded here: the workers change sys.path
ROOT, CODE = os.path.dirname(os.path.abspath(__file__)), os.environ.get("CODE", "d0c08b9")
TAG, NEW = os.environ.get("TAG", "combined"), os.environ.get("NEW", "new")  # rows go to results/grid_TAG_SUITE.jsonl; WT/NEW: worktree with the files FILES of CODE
FILES = ["graph_eml.py", "bench_unified.py"] + ["model.py", "infer.py"] * (CODE != "d0c08b9")
SUITES = "odd autofe fair_term random linreg nguyen poisson new_forms wide classic".split()

def git(d, *a): return subprocess.check_output(["git", "-C", d, *a], text=True).strip()
def rows(ref, path): return [json.loads(l) for l in git(ROOT, "show", f"{ref}:{path}").splitlines()]
def tree():
    d = f"{os.environ['WT']}/{NEW}"
    if not os.path.exists(d): git(ROOT, "worktree", "add", "--detach", d, "origin/grid-mae"); git(d, "checkout", CODE, "--", *FILES)
    assert git(d, "diff", CODE, "--", *FILES) == "" and set(git(d, "diff", "HEAD", "--name-only").split()) == set(FILES)

def one(s, c, k, B, mode):  # runs with cwd = WT/new
    sys.path[0] = os.getcwd()
    import icept as IC, graph_eml as G, bench_unified as U, bench_suites as BS, grid_v2 as GV, grid_mae as GM, bench_rand as BR, rand_like as L, resource
    assert all(m.__file__.startswith(os.getcwd() + "/") for m in (G, U, BS, GV, GM))
    if s == "real":  # the 28 development sets, splits of run_real.py; test points are measured y
        import run_real as R, data_papers as DP; X, y, _, tr, te, ex = R.split(*DP.load(c)[:2]); pts = [(X[te], y[te]), (X[ex], y[ex])]; X, y, noise = X[tr], y[tr], "normal"
    else: X, y, pts = GM.data(s, c, k)
    med = np.median(y); lim = None
    if s == "real": pass
    elif s == "random":
        D = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k); noise, Xg, fg, tol = BR.FIT[D["meta"]["noise_family"]], D["Xt"], D["ft"], 1e-6
        if D["meta"]["fam"] != "law": lim = lambda top: BR.nroots(D["terms"], top)
    elif s in ("fair_term", "new_forms"): _, _, Xg, fg, noise, _, _ = L.cell(s, GM.CELL[s].index((c, k))); tol = 1e-6
    elif s == "linreg":
        import bench_linreg as BL; beta, gamma = BL.sim(seed=k, **BL.REGIMES[c])[4:]; noise = "normal"
        want = [("x", int(j)) for j in np.flatnonzero(beta)] + ([] if gamma is None else [G.canon(("mul", ("x", int(gamma[0])), ("x", int(gamma[1]))))])
    else: Xv, yv, noise, Xg, fg, tol = GV.data(s, c, k); assert np.array_equal(Xv, X) and np.array_equal(yv, y)
    def verdict(r, dropped=False):
        st = r["st"]
        if s == "real": return False, None
        if s == "linreg": return st.top == 0 and sorted(map(repr, st.trees)) == sorted(map(repr, want)), None
        if s == "nguyen": e = np.abs(U.pred(st, Xg) - fg).max() / np.abs(fg).max(); return e < tol, e
        ok, info = IC.check(r, st, Xg, fg, tol, dropped); return ok and (lim is None or len(st.trees) <= lim(st.top)), info and info["maxerr"]
    fits, fit1 = {}, U.fit1
    def rec(X, y, nz, **kw): fits[nz] = fit1(X, y, nz, **kw); return fits[nz]
    U.fit1 = rec; kw = dict(seed=k) | ({} if mode == "nobudget" else dict(budget=B)) | (dict(chains=2) if s == "linreg" else {}); t = time.time()
    if mode.startswith("single:"): d = U.fit1(X, y, mode[7:], **kw)
    elif s == "linreg": d = U.fit1(X, y, noise, **kw)
    else: d = U.fit(X, y, noise, **kw)[1]
    raw = time.time() - t; st = d["st"]; out = {}; d0 = d; st = d.get("st0", st); d = d | dict(st=st); F = IC.fields(dict(eq=st), X.shape[1])  # printed before the intercept test and the grading, which may be cut
    print("ROW " + json.dumps(dict(secs=raw, key=U.key(st), constants=st.v.tolist(), expr=F["eq"]) | F), flush=True); A = IC.answers(d0); F = IC.fields(A, X.shape[1]); print("ROW " + json.dumps(F), flush=True); rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    for n, p in zip(("in", "ex"), pts):
        if p is None: continue
        Z, f = p; pr = U.pred(st, Z); bad = not np.isfinite(pr).all()
        out |= {"mse_" + n: 1. if bad else float(((pr - f) ** 2).mean() / ((med - f) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - f).mean() / np.abs(med - f).mean()), "nonfinite_" + n: bad}
    ok, err = verdict(d); F |= IC.grades(A, lambda q, dropped: dict(exact=bool(verdict(d | dict(st=q), dropped)[0])) | IC.errors(q, pts, med))
    per = {n: dict(exact=bool(verdict(r)[0]), logZ=round(r["logZ"], 2), lp=round(float(r["st"].lp), 2), mass=round(r["mass"], 4), size=sum(len(G.nodes(e)) for e in r["st"].trees) + len(r["st"].trees) + r["st"].top, secs_raw=round(r["secs"], 1), expanded=bool(r["expanded"]), sweeps=r["sweeps"], n_scored=r["n_scored"], key=U.key(r["st"]), v=r["st"].v.tolist()) for n, r in fits.items()}
    print(json.dumps(dict(secs=round(raw, 1), exact=bool(ok), maxerr=None if err is None or not np.isfinite(err) else float(err), expr=BS.equation(st, X.shape[1]), status="ok", key=U.key(st), rule_noise=d["noise"], noise=noise,
                          constants=st.v.tolist(), lp=round(float(st.lp), 2), rss_mb=rss, fits=per, **out, **F), default=lambda o: o.item()), flush=True)

def cal(P):
    def run(_): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=f"{os.environ['WT']}/v2", capture_output=True, check=True); return (time.time() - t) / 20.3
    return float(np.median(P.map(run, range(4), chunksize=1)))

def go(a):
    s, c, k, F, mode = a; t = time.time(); out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+"); B = .92 * 120 * F; cap = int((1.5 if mode != "nobudget" else 5) * 120 * F) + 60
    p = subprocess.Popen(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {cap} "$@"', "_", sys.executable, os.path.abspath(__file__), "one", s, c, str(k), str(B), mode], cwd=f"{os.environ['WT']}/{NEW}", stdout=out, stderr=err)
    _, status, ru = os.wait4(p.pid, 0); rc = p.returncode = os.waitstatus_to_exitcode(status); out.seek(0); err.seek(0); e = err.read()
    res = json.loads(out.read().splitlines()[-1]) if rc == 0 else dict(secs=round(time.time() - t, 1), exact=False, maxerr=None, expr="", key="", status="timeout" if rc == 124 else "oom" if "MemoryError" in e or rc in (-9, 137) else f"crash {rc}: {e[-600:]}", rss_mb=ru.ru_maxrss // 1024)
    return dict(suite=s, case=c, seed=k, method=TAG, budget=120) | res | dict(secs=round(res["secs"] / F, 1), secs_raw=res["secs"], host_factor=round(F, 3), code=CODE, mode=mode)

def audit():  # -> {(suite, case, seed): audit row of v2_new} (copied rows carry v2's verdict and time)
    return {(r["suite"], r["case"], r["seed"]): r for r in rows("origin/grid-audit", "results/audit_rows.jsonl") if r["method"] == "v2_new"}
def step1(): A = audit(); K = [k for k, r in A.items() if r.get("copied") and 55 < (r["secs"] or 0) <= 121]; assert len(K) == 65 and sum(A[k]["right"] for k in K) == 37; return K
def jobs(s):
    if "@" in s: s, k0 = s.split("@"); return [k for k in jobs(s) if str(k[2]) in k0.split(",") or f"{k[1]}:{k[2]}" in k0.split(",")]  # some seeds, or CASE:SEED
    if s == "real": return [("real", c, 0) for c in dict.fromkeys(r["dataset"] for r in rows("origin/paper-benchmarks", "results/real_paper.jsonl"))]
    if s == "linreg": sys.path.append(f"{os.environ['WT']}/{NEW}"); import bench_linreg as BL; return [("linreg", c, k) for c in BL.REGIMES for k in range(5)]
    return [k for k in audit() if k[0] == s]

def path(s): s = s.split("@")[0]; return f"{ROOT}/results/grid_{TAG}_{s}.jsonl"
def done(f): return {(r["suite"], r["case"], r["seed"], r["mode"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
def run(P, J, file):  # J = [(suite, case, seed, mode)]; file(suite) -> output path
    J = [j for j in J if j not in done(file(j[0]))]
    if not J: return
    F = cal(P); print(J[0][0], "host factor", round(F, 3), len(J), "runs", flush=True)
    for r in P.imap_unordered(go, [(s, c, k, F, m) for s, c, k, m in J]):
        open(file(r["suite"]), "a").write(json.dumps(r) + "\n"); print(r["suite"], r["case"], r["seed"], r["mode"], r["status"][:80], r["exact"], r["secs"], r["rss_mb"], flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]); sys.exit()
    tree()
    with ThreadPool(4) as P:
        for a in sys.argv[1:]:
            if a == "step1": run(P, [(*k, "main") for k in step1()], path)
            elif a == "diag":
                R = {(r["suite"], r["case"], r["seed"]): r for s in SUITES if os.path.exists(path(s)) for r in map(json.loads, open(path(s)))}; A = audit()
                lost = [k for k in step1() if A[k]["right"] and not (R[k]["exact"] and R[k]["secs"] <= 120)]; nz = {}
                for k in lost:
                    b, f = A[k]["src"].split(":"); nz[k] = {(r["case"].split("|")[0] if k[0] == "random" else r["case"], r["seed"]): r["rule_noise"] for r in rows(f"origin/{b}", f"results/{f}.jsonl") if r["status"] == "ok"}[k[1:]]
                run(P, [(*k, m) for k in lost for m in (f"single:{nz[k]}", "nobudget")], lambda s: f"{ROOT}/results/grid_{TAG}_diag.jsonl")
            else: run(P, [(*k, "main") for k in jobs(a)], path)
    print("ALL DONE", flush=True)
