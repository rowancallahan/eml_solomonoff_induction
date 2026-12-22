"""Linear packages (BoomSpikeSlab, susieR, LassoCV) on the comparison suites, through bl_grid.m_lin (bl_ref for R).
usage: python lin_grid.py run SUITE [N]   (N = smoke test: first N jobs, printed, not saved) | python lin_grid.py check | python lin_grid.py table
boom, susier_Lp on x; susier_pairs, lasso on [x, x_i x_j]; suffix _log = the same fit on log x -> log y (status nonpositive if any x or y <= 0).
120 s wall per fit (R start included), 1 thread, 4 processes, 3.5 GB address space per fit. Rows: results/grid_<package>_<suite>.jsonl"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, glob, signal, threading, resource, shutil, subprocess, tempfile, itertools, multiprocessing.pool, numpy as np, sympy as sp
import bl_grid as B, rand_base as RB
from sympy.printing.str import StrPrinter
class Full(StrPrinter):  # floats at round-trip precision, equations never cut
    def _print_Float(self, e): return repr(float(e))
show = Full().doprint
BUDGET, MEM = 120, int(float(os.environ.get("MEM", 3.5e9)))
M = ["boom", "susier_Lp", "susier_pairs", "lasso"]; PKG = dict(boom="boom", susier_Lp="susier", susier_pairs="susier", lasso="lasso")
SUITES = ["random", "fair_term", "classic", "new_forms", "wide", "nguyen", "poisson", "srbench0", "srbench1", "linreg", "odd", "autofe"]
RANDLIKE = ("random", "fair_term", "classic", "new_forms"); SKIP = ("N05", "N06", "N11", "N18", "N26")

def keys(s):  # -> [(case, seed)]
    if s == "random": return [(f"{r['suite']}|{r['seed']}", r["seed"]) for r in RB.subset()]
    if s == "classic": import rand_like as L; return [(f"{n}|{l}", sd) for n, l, sd in L.GRID]
    if s == "new_forms": import rand_like as L, new_forms as NF; return [(f"{n}|{l}", sd) for n, l, sd in itertools.product(NF.NEW, L.BC.LVL, (0, 1, 2)) if n[:3] not in SKIP]
    if s == "fair_term": import bench_classic as BC; return [(n, sd) for n, sd in itertools.product(BC.T, (0, 1, 2))]
    if s in ("wide", "poisson", "odd", "autofe"): return B.keys(s)
    if s == "nguyen": return [(f"nguyen{k}", sd) for k, sd in itertools.product(range(1, 13), range(3))]
    if s.startswith("srbench"): import srbench as S; return [(n, 0) for n in S.SUBSET]
    import bench_linreg as BL; return [(n, sd) for n, sd in itertools.product(BL.REGIMES, range(5))]

def methods(s): return M if s == "linreg" else M + [m + "_log" for m in M]  # Gaussian x in linreg: no _log
def data(s, case, seed):  # -> X, y, info for the scorer
    if s in RANDLIKE:
        import rand_like as L, bench_rand as BR
        if s == "random": kind, sd = case.split("|"); D = (BR.sim_rand if kind == "rand_rand" else BR.rand_classic)(int(sd))
        else:
            i = [k for k in range({"classic": 240, "new_forms": 240, "fair_term": 120}[s]) if named(s, k) == (case, seed)]; assert len(i) == 1
            X, y, Xt, ft, _, me, _ = L.cell(s, i[0]); D = dict(X=X, y=y, Xt=Xt, ft=ft, terms=me["terms"], meta=dict(seed=seed, fam="law"))
        return D["X"], D["y"], D
    if s in ("wide", "poisson", "odd", "autofe"): X, y, Xc, fc, _, _, tol, _ = B.data(s, case, seed); return X, y, dict(Xt=Xc, ft=fc, tol=tol)
    if s == "nguyen":
        import run_paper as P; X, y0, t = P.D.gen(case); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0))
        Xg = P.grid(X); return X, y, dict(Xt=Xg, ft=P.truth_fn(t, X.shape[1])(*Xg.T))
    if s.startswith("srbench"):
        import srbench as S; X, y, _, _, ft, truth, syms = S.load(case, {"srbench0": 0, "srbench1": .01}[s], seed)
        Xt = S.load(case, 0, seed)[2]; return X, y, dict(Xt=Xt, ft=ft, truth=truth, syms=syms)
    import bench_linreg as BL; X, y, Xt, _, beta, g = BL.sim(seed=seed, **BL.REGIMES[case]); xs = B.F.SYM(X.shape[1])
    true = {xs[j] for j in np.flatnonzero(beta)} | ({xs[g[0]] * xs[g[1]]} if g else set())
    return X, y, dict(Xt=Xt, ft=1 + Xt @ beta + (g[2] * Xt[:, g[0]] * Xt[:, g[1]] if g else 0), true=true)

def named(s, k):
    import rand_like as L, new_forms as NF, bench_classic as BC
    if s == "classic": n, l, sd = L.GRID[k]; return f"{n}|{l}", sd
    if s == "new_forms": n, l, sd = list(itertools.product(NF.NEW, BC.LVL, (0, 1, 2)))[k]; return f"{n}|{l}", sd
    return tuple(list(itertools.product(BC.T, (0, 1, 2)))[k])

def split(lin):  # linear expression -> intercept, [(coef, feature)]
    T = [t.as_coeff_Mul() for t in sp.Add.make_args(lin)]; return float(sum(c for c, f in T if f == 1)), [(c, f) for c, f in T if f != 1]
def monomial(a, T):  # exp(a + sum c log x [+ sum c log x log x]) as a product
    fac = [f ** c if f.is_Symbol else sp.exp(c * sp.Mul(*map(sp.log, f.args))) for c, f in T]; return sp.Mul(sp.Float(np.exp(a)), *fac)

def lstsq_err(feats, info, log):  # max rel. error of the best (intercept + coefficients) on these features against the noiseless target; also the coefficients' relative size
    X, f = info["Xt"], np.asarray(info["ft"], float); xs = B.F.SYM(X.shape[1])
    if log and (X.min() <= 0 or f.min() <= 0): return None, None
    Z = np.log(X) if log else X; A = np.c_[np.ones(len(f)), *[np.broadcast_to(sp.lambdify(xs, g, "numpy")(*Z.T), f.shape) for g in feats]]
    t = np.log(f) if log else f; v = np.linalg.lstsq(A, t, rcond=None)[0]; mu = A @ v; mu = np.exp(mu) if log else mu
    return float(np.abs(mu - f).max() / np.abs(f).max()), np.abs(v[1:]) * A[:, 1:].std(0) / t.std()

def score(s, e, T, info, log):  # e: the fitted formula, T: [(coef, feature)] -> dict(exact, maxerr, ...)
    feats = [f for _, f in T]; err, size = lstsq_err(feats, info, log) if len(feats) < len(info["ft"]) // 2 else (None, None)
    if s in RANDLIKE:
        if not log:
            ok, err, n = RB.score(sp.Add(*feats), info) if len(feats) < 1000 else (False, None, len(feats)); return dict(exact=int(ok and n <= RB.nroots(info)), maxerr=err)
        if len(feats) > 30: return dict(exact=0, maxerr=err)  # junk exponents could only pass by refitting to 0, which the drop-one test rejects
        ok, err, n = RB.score(e, info); ok = ok and n <= RB.nroots(info) and not (len(T) > 1 and any(RB.score(monomial(float(sp.log(e.as_coeff_Mul()[0])), T[:i] + T[i + 1:]), info)[0] for i in range(len(T))))
        return dict(exact=int(ok), maxerr=err)
    if s in ("wide", "poisson", "odd", "autofe"): return dict(exact=int(len(e.atoms(sp.Float)) <= 60 and B.exact(e, info["Xt"], info["ft"], info["tol"])), maxerr=err)
    if s == "linreg": return dict(exact=int(set(feats) == info["true"]), maxerr=err)
    with np.errstate(all="ignore"): mu = np.broadcast_to(np.asarray(B.F.lam(e, info["Xt"].shape[1])(info["Xt"]), float), info["ft"].shape)
    err = float(np.abs(mu - info["ft"]).max() / np.abs(info["ft"]).max()) if np.isfinite(mu).all() else None
    if s == "nguyen": return dict(exact=int(err is not None and err < 1e-2), maxerr=err, exact_strict=int(err is not None and err < 1e-6))
    import srbench as S; big = sum(abs(float(c)) >= 5e-4 for c in e.atoms(sp.Float)) > 60  # no ground truth has > 60 constants; simplify would only time out
    a, b = (False, False) if big else S.solved(info["truth"], e.xreplace(dict(zip(B.F.SYM(len(info["syms"])), info["syms"]))))
    return dict(exact=int(bool(a)), exact_clean=int(bool(b)), maxerr=err, simplify_timeout=a is None)

def one(s, case, seed, m):
    seed = int(seed); X, y, info = data(s, case, seed); print("DATA", flush=True); base, log = m.removesuffix("_log"), m.endswith("_log"); row = dict(suite=s, case=case, seed=seed, method=m, budget=BUDGET)
    if s == "new_forms": row |= dict(law=case.split("|")[0], lvl=float(case.split("|")[1]))  # join by name; seed = noise seed
    if log and (X.min() <= 0 or y.min() <= 0): return row | dict(secs=0, exact=0, maxerr=None, expr="", status="nonpositive")
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]; resource.setrlimit(resource.RLIMIT_AS, (MEM, hard))  # soft limit: lifted again for scoring
    def kill(): print("TIMEOUT", flush=True); os.killpg(0, signal.SIGKILL)  # group of the outer `timeout`: python and Rscript
    w = threading.Timer(BUDGET, kill); w.daemon = True; w.start(); t = time.time(); e, _ = B.m_lin(base, np.log(X) if log else X, np.log(y) if log else y, seed % 2 ** 32); secs = round(time.time() - t, 1); w.cancel(); print("FITDONE", flush=True)
    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    a, T = split(e)
    if not T: return row | dict(secs=secs, exact=0, maxerr=None, expr=show(e), status="empty")
    if log: e = monomial(a, T)
    return row | dict(secs=secs, expr=show(e), status="ok", nfeat=len(T)) | score(s, e, T, info, log)

def go(j):
    s, case, seed, m = j; d = tempfile.mkdtemp()
    r = subprocess.run(["timeout", "-s", "KILL", "900", sys.executable, "lin_grid.py", "one", s, case, str(seed), m], capture_output=True, text=True, env=os.environ | dict(TMPDIR=d))
    shutil.rmtree(d); out = r.stdout.strip().split("\n")
    if r.returncode == 0: return out[-1]
    fail = lambda st, secs: json.dumps(dict(suite=s, case=case, seed=seed, method=m, budget=BUDGET, secs=secs, exact=0, maxerr=None, expr="", status=st))
    if "TIMEOUT" in out: return fail("timeout", BUDGET)
    assert "FITDONE" not in out, (j, r.returncode, r.stderr[-2000:])  # a failure in scoring is ours, not the method's
    assert "DATA" in out or "MemoryError" in r.stderr, (j, r.returncode, r.stderr[-2000:])  # data loading is ours too
    oom = "MemoryError" in r.stderr or "cannot allocate" in r.stderr or "Unable to allocate" in r.stderr
    print("FAIL", j, r.returncode, r.stderr[-600:], file=sys.stderr, flush=True)
    return fail("oom" if oom else "crash: " + r.stderr.strip().split("\n")[-1][:200], None)

path = lambda s, m: f"results/grid_{PKG[m.removesuffix('_log')]}_{s}.jsonl"
def run(s, n=None):
    done = {(r["case"], r["seed"], r["method"]) for fn in glob.glob(f"results/grid_*_{s}.jsonl") for r in map(json.loads, open(fn))}
    jobs = [(s, c, sd, m) for c, sd in keys(s) for m in methods(s) if (c, sd, m) not in done]
    if n: jobs = jobs[:int(n)]
    with multiprocessing.pool.ThreadPool(4) as P:
        for line in P.imap_unordered(go, jobs):
            if n: print(line, flush=True)
            else:
                with open(path(s, json.loads(line)["method"]), "a") as f: f.write(line + "\n")
    print(s, "done", len(jobs))

def recut(s):  # rerun rows whose equation was cut at 400 characters; replace them; print every exact / status / maxerr mismatch
    old = {(r["case"], r["seed"], r["method"]): r for fn in glob.glob(f"results/grid_*_{s}.jsonl") for r in map(json.loads, open(fn)) if len(r["expr"]) == 400}
    with multiprocessing.pool.ThreadPool(4) as P: new = {(r["case"], r["seed"], r["method"]): r for r in map(json.loads, P.imap_unordered(go, [(s, *k) for k in old]))}
    same = lambda a, b: a == b if a is None or b is None else bool(np.isclose(a, b, rtol=1e-4, atol=1e-9))
    bad = [(k, old[k]["exact"], new[k]["exact"], old[k]["status"], new[k]["status"], old[k]["maxerr"], new[k]["maxerr"]) for k in old if not (old[k]["exact"] == new[k]["exact"] and old[k]["status"] == new[k]["status"] and same(old[k]["maxerr"], new[k]["maxerr"]))]
    for fn in glob.glob(f"results/grid_*_{s}.jsonl"):
        rows = [json.loads(l) for l in open(fn)]; out = [new.get((r["case"], r["seed"], r["method"]), r) for r in rows]; assert len(out) == len(rows)
        open(fn, "w").write("".join(json.dumps(r) + "\n" for r in out))
    for b in bad: print("DIFF", s, *b)
    print(s, "recut", len(old), "differ", len(bad))

def oom(s):  # rerun the oom rows one at a time with 12 GB address space; each replaces its row as soon as it finishes
    os.environ["MEM"] = "12e9"
    for fn in glob.glob(f"results/grid_*_{s}.jsonl"):
        for k in [(r["case"], r["seed"], r["method"]) for r in map(json.loads, open(fn)) if r["status"] == "oom"]:
            new = json.loads(go((s, *k))) | dict(mem_gb=12); rows = [json.loads(l) for l in open(fn)]; out = [new if (r["case"], r["seed"], r["method"]) == k else r for r in rows]
            open(fn, "w").write("".join(json.dumps(r) + "\n" for r in out)); print(*k, new["status"], new["exact"], new["secs"], flush=True)

def check():  # every scorer accepts a correct answer and rejects the same answer with one junk feature
    def t(s, case, seed, T, a, log, want):
        info = data(s, case, seed)[2]; e = monomial(a, T) if log else sp.Float(a) + sum(c * f for c, f in T); got = score(s, e, T, info, log)["exact"]; assert got == want, (s, case, T, got)
        print("ok", s, case, "log" if log else "lin", want)
    x = B.F.SYM(1000); F = sp.Float
    for s, c, sd, T, a, log in [("classic", "kinetic m v^2/2|0.05", 0, [(F(1.01), x[0]), (F(1.98), x[1])], -.7, True), ("wide", "x*y|rel", 0, [(F(1.), x[0] * x[1])], 0., False), ("wide", "x*y|abs", 0, [(F(.99), x[0]), (F(1.02), x[1])], 0., True),
                                ("classic", "Lorentz q (E + v B)|0.05", 0, [(F(1.1), x[0] * x[1]), (F(.9), x[0] * x[2] * x[3])], 0., False),
                                ("fair_term", "potential m g h", 0, [(F(9.), x[0] * x[1]), (F(3.), x[0])], 0., False)]:
        t(s, c, sd, T, a, log, 1); t(s, c, sd, T + [(F(.01), x[0] ** 3)], a, log, 0) if not log else t(s, c, sd, T + [(F(.01), x[0] * x[1])], a, log, 0)
    info = data("linreg", "p100_int", 0)[2]; T = [(F(1.), f) for f in info["true"]]
    t("linreg", "p100_int", 0, T, 1., False, 1); t("linreg", "p100_int", 0, T[1:], 1., False, 0)
    S = next((c, sd) for c, sd in keys("random") if c.startswith("rand_rand") and data("random", c, sd)[2]["meta"]["fam"] == "sparse_lin")
    D = data("random", *S)[2]; X = D["Xt"]; cols = [j for j in range(X.shape[1]) if any(tm.endswith(f"x{j + 1}") for tm in D["terms"])]; T = [(F(1.), x[j]) for j in cols]
    t("random", *S, T, 0., False, 1); junk = next(j for j in range(X.shape[1]) if j not in cols) if len(cols) < X.shape[1] else None
    if junk is not None: t("random", *S, T + [(F(.1), x[junk])], 0., False, 0)
    n = "feynman_I_12_5"; info = data("srbench0", n, 0)[2]; t("srbench0", n, 0, [(F(1.), x[0] * x[1])], 0., False, 1)
    t("srbench1", n, 0, [(F(1.), x[0]), (F(1.), x[1])], 0., True, 1); t("srbench0", n, 0, [(F(1.), x[0] * x[1]), (F(.1), x[0])], 0., False, 0)

def table():
    R = [json.loads(l) for fn in glob.glob("results/grid_*.jsonl") for l in open(fn)]
    for s in SUITES:
        for m in M + [m + "_log" for m in M]:
            r = [x for x in R if x["suite"] == s and x["method"] == m]
            if r: c = lambda st: sum(x["status"].startswith(st) for x in r); ok = [x["secs"] for x in r if x["secs"] is not None and x["status"] != "nonpositive"]; print(f"{s} {m}: {sum(x['exact'] for x in r)}/{len(r)} timeout {c('timeout')} oom {c('oom')} crash {c('crash')} empty {c('empty')} nonpos {c('nonpositive')} med {np.median(ok) if ok else 0:.1f} s")

if __name__ == "__main__":
    if sys.argv[1] == "one": print(json.dumps(one(*sys.argv[2:])))
    else: globals()[sys.argv[1]](*sys.argv[2:])
