"""SISSO++ / pysindy / autofeat on the suites of the comparison grid. Adapters, data and checks are imported from the existing files.
usage: python grid.py run PKG SUITE [LIMIT] | one PKG SUITE CASE SEED      PKG in sindy autofeat sissopp
Rows: results/grid_PKG_SUITE.jsonl (resumable). exact = the suite's recovery check. maxerr: max rel. error on the check set, after the
refit for new_forms / fair_term / random (rand_base.score), of the returned formula elsewhere. secs = the fit (budget on the fit only)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, types, signal, resource, itertools, subprocess, tempfile, multiprocessing.pool, numpy as np, sympy as sp
MEM, CHECK = int(3.5 * 2 ** 30), 300
METHOD = dict(sindy="sindy", autofeat="autofeat", sissopp="sissopp")
budget = lambda suite: 600 if suite.startswith("srbench") else 120

def keys(suite):
    if suite in ("new_forms", "fair_term"):
        import bench_classic as BC, new_forms as NF
        names = [n for n in NF.NEW if n[:3] not in ("N05", "N06", "N11", "N18", "N26")] if suite == "new_forms" else list(BC.T)
        return [(f"{n}|{l}" if suite == "new_forms" else n, s) for n in names for l in (BC.LVL if suite == "new_forms" else [.05]) for s in (0, 1, 2)]
    if suite == "random": import rand_base as RB; return [(r["suite"], r["seed"]) for r in RB.subset()]
    if suite == "nguyen": return [(f"nguyen{k}", s) for k in range(1, 13) for s in range(3)]
    if suite == "linreg": import bench_linreg as L; return [(n, s) for n in L.REGIMES for s in range(5)]
    if suite.startswith("srbench"): import srbench as S; return [(n, 0) for n in S.SUBSET]
    sys.modules["bench"] = types.SimpleNamespace(TARGETS={})  # bl_grid.keys imports bench (jax) for the single suite only
    import bl_grid; return bl_grid.keys(suite)

def data(suite, case, seed):  # -> X, y, check(expr) -> (exact, maxerr)
    if suite in ("new_forms", "fair_term", "random"):
        import rand_base as RB, bench_rand as BR
        if suite == "random":
            D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); r = [r for r in RB.subset() if (r["suite"], r["seed"]) == (case, seed)][0]
            assert D["truth"] == r.get("truth", D["truth"])
        else:
            import bench_classic as BC, new_forms as NF
            if suite == "new_forms": n, l = case.split("|"); i = list(itertools.product(NF.NEW, BC.LVL, (0, 1, 2))).index((n, float(l), seed))
            else: i = list(itertools.product(BC.T, (0, 1, 2))).index((case, seed))
            D = RB.like(suite, i)
        def check(e):
            terms = [t for t in sp.Add.make_args(e) if t.free_symbols]
            if min(len(terms), sum(bool(t.free_symbols) for t in sp.Add.make_args(sp.expand(e)))) > RB.nroots(D) or len(e.atoms(sp.Float)) >= len(D["ft"]): return False, None
            ok, err, n = RB.score(e, D); return ok and n <= RB.nroots(D), err
        return D["X"], D["y"], check
    if suite == "linreg":
        import bench_linreg as L
        cfg = L.REGIMES[case]; X, y, Xt, _, beta, gamma = L.sim(seed=seed, **cfg); ft = 1 + Xt @ beta + (0 if gamma is None else gamma[2] * Xt[:, gamma[0]] * Xt[:, gamma[1]])
        def check(e):  # as bench_unified.linreg: exactly the true inputs, plus exactly the true product when there is one
            bh, gh, other = np.zeros(cfg["p"]), None, 0
            if len(sp.Add.make_args(e)) > 500: return False, maxerr(e, Xt, ft)
            ix = {s: j for j, s in enumerate(XS)}
            for m, c in sp.expand(e).as_coefficients_dict().items():
                if not m.free_symbols or c == 0: continue
                num, m = m.as_independent(*ix, as_Add=False); c *= num; d = m.as_powers_dict()
                if m in ix: bh[ix[m]] = float(c)
                elif gh is None and all(b in ix for b in d) and list(d.values()) == [1, 1]: gh = (*[ix[b] for b in d], float(c))
                else: other += 1
            sc = L.score(beta, bh, gamma, gh)
            return bool(sc["tp"] == sc["k"] and sc["fp"] == 0 and not other and (gh is None if gamma is None else sc["interaction"])), maxerr(e, Xt, ft)
        return X, y, check
    if suite.startswith("srbench"):
        import srbench as S
        X, y, Xt, _, ft, truth, s = S.load(case, dict(srbench0=0, srbench1=.01)[suite], seed)
        def check(e):
            model = e.xreplace(dict(zip(XS, s)))
            return bool(S.solved(truth, model)[0]), maxerr(e, Xt, ft)
        return X, y, check
    if suite == "nguyen":
        import data_papers as D, run_paper as R
        X, y0, t = D.gen(case); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0)); Xg = R.grid(X); fg = R.truth_fn(t, X.shape[1])(*Xg.T)
    else:
        import bl_grid
        X, y, Xg, fg, _, _, tol, _ = bl_grid.data(suite, case, seed)
    import bl_grid
    return X, y, lambda e: (bl_grid.exact(e, Xg, fg, 1e-6 if suite == "nguyen" else tol), maxerr(e, Xg, fg))

XS = None  # the input symbols x1.., set from the training X: positive symbols only if all inputs are (else sqrt(x^2) -> x)
def set_syms(X):
    global XS; XS = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if X.min() > 0 else {"real": True}))
    import baselines_fm as B; B.SYM = lambda p: XS  # used by the adapters and by bl_grid.exact
def maxerr(e, Xg, fg):
    with np.errstate(all="ignore"): mu = np.broadcast_to(np.asarray(sp.lambdify([XS], e, ["numpy", "scipy"])(list(Xg.T)), float), fg.shape)
    v = float(np.abs(mu - fg).max() / np.abs(fg).max()); return v if np.isfinite(v) else None

def fitter(pkg, X, y):  # imports happen here, before the clock starts; -> () -> expression in XS
    if pkg == "sindy":
        import pysindy, bench_classic as BC
        BC.refit_sympy = lambda *a: False  # its own check; ours runs after the clock
        def f():
            s = BC.run_sindy(X, y, None, None)["expr"]; return sp.sympify(s, locals={f"x{j}": v for j, v in enumerate(XS)})
        return f
    import baselines_fm as B
    if pkg == "autofeat":
        import autofeat
        def f():
            e, pred = B.m_autofeat(X, y); a, b = B.lam(e, X.shape[1])(X), pred(X)
            assert np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max()), "expression != fitted model"; return e
        return f
    return lambda: B.m_sissopp(X, y)[0]

def one(pkg, suite, case, seed):
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    X, y, check = data(suite, case, seed); set_syms(X)
    if "rand_base" in sys.modules: sys.modules["rand_base"].SYM = lambda p: XS  # rand_base.score
    fit = fitter(pkg, X, y)
    signal.alarm(budget(suite)); t = time.time(); e = fit(); secs = time.time() - t; signal.alarm(0)  # SIGALRM default action: the process dies
    print("FIT", round(secs, 1), flush=True)
    signal.alarm(CHECK); ok, err = check(e) if e.free_symbols else (False, None); signal.alarm(0)
    print(json.dumps(dict(exact=bool(ok), maxerr=err, expr=str(e)[:400], status="ok" if e.free_symbols else "empty")))

def job(pkg, suite, case, seed):
    with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as er:
        p = subprocess.Popen([sys.executable, "grid.py", "one", pkg, suite, case, str(seed)], stdout=o, stderr=er, start_new_session=True); rc = p.wait()
        subprocess.run(["pkill", "-KILL", "-g", str(p.pid)])  # SISSO++ grandchild of a killed fit
        o.seek(0); er.seek(0); out, err = o.read().splitlines(), er.read()
    fit = [float(l.split()[1]) for l in out if l.startswith("FIT ")]
    row = dict(suite=suite, case=case, seed=seed, method=METHOD[pkg], budget=budget(suite), secs=fit[0] if fit else None, exact=False, maxerr=None, expr=None)
    if rc == 0: return row | json.loads(out[-1])
    last = (err.strip().splitlines() or [""])[-1][-300:]
    oom = rc == -9 or any(s in err for s in ("MemoryError", "bad_alloc", "Unable to allocate", "Cannot allocate", "Memory allocation"))
    status = ("check_timeout" if fit else "timeout") if rc == -signal.SIGALRM else "oom" if oom else "crash"
    return row | dict(status=status, secs=fit[0] if fit else budget(suite) if status == "timeout" else None, expr=None if status != "crash" else f"rc {rc}: {last}")

def run(pkg, suite, limit=None):
    out = f"results/grid_{pkg}_{suite}.jsonl"; done = {(r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [k for k in keys(suite) if k not in done][:int(limit) if limit else None]
    with multiprocessing.pool.ThreadPool(4) as P, open(out, "a") as f:
        for r in P.imap_unordered(lambda k: job(pkg, suite, *k), jobs): print(json.dumps(r), file=f, flush=True)
    R = [json.loads(l) for l in open(out)]; assert len({(r["case"], r["seed"]) for r in R}) == len(R)
    import collections
    print(pkg, suite, f"exact {sum(r['exact'] for r in R)}/{len(R)}", dict(collections.Counter(r["status"] for r in R)), "median secs", np.median([r["secs"] for r in R if r["secs"] is not None] or [0]))

if __name__ == "__main__":
    if sys.argv[1] == "one": one(*sys.argv[2:5], int(sys.argv[5]))
    else: run(*sys.argv[2:])
