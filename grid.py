"""SISSO++ / pysindy / autofeat on the suites of the comparison grid. Adapters, data and checks are imported from the existing files.
usage: python grid.py run PKG SUITE [LIMIT] | redo PKG SUITE fail|cut | backfill PKG SUITE | report PKG SUITE | one PKG SUITE CASE SEED SETTING      PKG in sindy autofeat sissopp
Rows: results/grid_PKG_SUITE.jsonl (resumable). exact = the suite's recovery check. maxerr: max rel. error on the check set, after the refit for new_forms / fair_term / random
(rand_base.score), of the returned formula elsewhere. heldout: RMSE / sd of the returned formula (never refitted) on the noiseless held-out set.
secs_raw = the fit on this host, secs = secs_raw / host_factor; time limit 120 s (srbench 600) x host_factor; memory 8 GB (address space).
SISSO++: dimension by 5-fold CV, one-standard-error rule; the time limit is on the main fit, folds are timed apart (secs_cv, limit 5x); BIC pick in *_bic columns."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, types, signal, resource, itertools, subprocess, tempfile, multiprocessing.pool, numpy as np, sympy as sp
MEM, CHECK = 8 * 2 ** 30, 300
FACTOR = json.loads(open("results/grid_host_grid-sisso.jsonl").readline())["factor"]  # this host / reference host
SETTINGS = dict(sindy=(3, 2, 1), autofeat=(2, 1, 0), sissopp=(2, 1, 0))  # polynomial degree / feateng_steps / max_rung: the next one on oom or timeout
budget = lambda suite: 600 if suite.startswith("srbench") else 120

def keys(suite):
    if suite == "classic": import bench_classic as BC; return [(f"{n}|{l}", s) for n in BC.T for l in BC.LVL for s in (0, 1, 2)]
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

def data(suite, case, seed):  # -> X, y, check(expr) -> (exact, maxerr), held-out inputs, held-out noiseless target
    if suite == "classic":
        import bench_classic as BC, baselines_fm as B
        n, l = case.split("|"); X, y, Xg, fg = BC.data(n, float(l), seed)
        return X, y, lambda e: (B.consts_err(e, XS, Xg, fg)[0], maxerr(e, Xg, fg)), Xg, fg  # the classic rows' check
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
        return D["X"], D["y"], check, D["Xt"], D["ft"]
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
        return X, y, check, Xt, ft
    if suite.startswith("srbench"):
        import srbench as S
        X, y, Xt, _, ft, truth, s = S.load(case, dict(srbench0=0, srbench1=.01)[suite], seed)
        def check(e):
            model = e.xreplace(dict(zip(XS, s)))
            return bool(S.solved(truth, model)[0]), maxerr(e, Xt, ft)
        return X, y, check, Xt, ft
    if suite == "nguyen":
        import data_papers as D, run_paper as R
        X, y0, t = D.gen(case); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0)); Xg = R.grid(X); fg = R.truth_fn(t, X.shape[1])(*Xg.T)
    else:
        import bl_grid
        X, y, Xg, fg, _, _, tol, _ = bl_grid.data(suite, case, seed)
    import bl_grid
    return X, y, lambda e: (bl_grid.exact(e, Xg, fg, 1e-6 if suite == "nguyen" else tol), maxerr(e, Xg, fg)), Xg, fg

XS = None  # the input symbols x1.., set from the training X: positive symbols only if all inputs are (else sqrt(x^2) -> x)
def set_syms(X):
    global XS; XS = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if X.min() > 0 else {"real": True}))
    import baselines_fm as B; B.SYM = lambda p: XS  # used by the adapters and by bl_grid.exact
def values(e, Xg, fg):
    with np.errstate(all="ignore"): return np.broadcast_to(np.asarray(sp.lambdify([XS], e, ["numpy", "scipy"])(list(Xg.T)), float), fg.shape)
def maxerr(e, Xg, fg):
    v = float(np.abs(values(e, Xg, fg) - fg).max() / np.abs(fg).max()); return v if np.isfinite(v) else None
def heldout(e, Xh, fh):  # RMSE of the returned formula on the noiseless held-out target / sd of that target
    with np.errstate(all="ignore"): v = float(np.sqrt(np.mean((values(e, Xh, fh) - fh) ** 2)) / np.std(fh))
    return v if np.isfinite(v) else None
def parse(text): return sp.sympify(text, locals={str(v): v for v in XS})
def full(e): return sp.sstr(e, full_prec=True)

def fitter(pkg, X, y, setting):  # sindy, autofeat: imports happen here, before the clock starts; -> () -> expression in XS
    if pkg == "sindy":
        import pysindy, bench_classic as BC
        P = pysindy.PolynomialLibrary; pysindy.PolynomialLibrary = lambda degree: P(degree=setting)
        BC.refit_sympy = lambda *a: False  # its own check; ours runs after the clock
        return lambda: sp.sympify(BC.run_sindy(X, y, None, None)["expr"], locals={f"x{j}": v for j, v in enumerate(XS)})
    import autofeat, functools, baselines_fm as B
    autofeat.AutoFeatRegressor = functools.partial(autofeat.AutoFeatRegressor, feateng_steps=setting)
    def f():
        e, pred = B.m_autofeat(X, y); a, b = B.lam(e, X.shape[1])(X), pred(X)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max()), "expression != fitted model"; return e
    return f

def sisso(X, y, mode, rung):  # sisso_dims.py under the conda env
    d = tempfile.mkdtemp(); np.save(f"{d}/X.npy", X); np.save(f"{d}/y.npy", y)
    out = subprocess.run([os.path.expanduser("~/miniconda/envs/ref/bin/python"), "sisso_dims.py", f"{d}/X.npy", f"{d}/y.npy", mode, str(rung)], check=True, stdout=subprocess.PIPE, text=True).stdout
    return json.loads([l for l in out.splitlines() if l.startswith("OUT ")][-1][4:])

def one_se(mse):  # mse[fold][dim] -> smallest dimension (1..3) with mean <= min mean + 1 SE of the minimum over the folds
    F = np.nan_to_num(np.array(mse, float), nan=np.inf, posinf=np.inf); m = F.mean(0); i = m.argmin()
    with np.errstate(all="ignore"): se = np.nan_to_num(F[:, i].std(ddof=1) / np.sqrt(len(F)))
    return int(np.argmax(m <= m[i] + se)) + 1

def emit(tag, d): print(tag, json.dumps(d), flush=True)  # the parent merges every tagged line into the row, also after a kill
def one(pkg, suite, case, seed, setting):
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    X, y, check, Xh, fh = data(suite, case, seed); set_syms(X)
    if "rand_base" in sys.modules: sys.modules["rand_base"].SYM = lambda p: XS  # rand_base.score
    rung = 2 if setting is None else setting
    fit = (lambda: sisso(X, y, "fit", rung)) if pkg == "sissopp" else fitter(pkg, X, y, setting)
    limit = int(round(budget(suite) * FACTOR))
    signal.alarm(limit); t = time.time(); r = fit(); raw = time.time() - t; signal.alarm(0)  # SIGALRM default action: the process dies
    emit("ROW", dict(secs_raw=round(raw, 2), secs=round(raw / FACTOR, 2)))
    if pkg == "sissopp":
        dims = [dict(dim=i + 1, **d) for i, d in enumerate(r)]; bic = min(dims, key=lambda d: d["bic"])
        emit("ROW", dict(dims=dims, expr_bic=bic["expr"], dim_bic=bic["dim"]))
        signal.alarm(5 * limit); t = time.time(); mse = sisso(X, y, "cv", rung); emit("ROW", dict(secs_cv=round((time.time() - t) / FACTOR, 2))); signal.alarm(0)
        for d in dims: d["fold_mse"] = [f[d["dim"] - 1] for f in mse]
        k = one_se(mse); emit("ROW", dict(dims=dims, dim=k))
        e, ebic = parse(dims[k - 1]["expr"]), parse(bic["expr"])
    else: e = r
    emit("ROW", dict(expr=full(e), heldout=heldout(e, Xh, fh)))
    signal.alarm(CHECK); ok, err = check(e) if e.free_symbols else (False, None)
    emit("ROW", dict(exact=bool(ok), maxerr=err, status="ok" if e.free_symbols else "empty"))
    if pkg == "sissopp": emit("ROW", dict(exact_bic=bool(check(ebic)[0]), heldout_bic=heldout(ebic, Xh, fh)))
    if suite == "classic":
        import bl_grid; emit("ROW", dict(exact_strict=bool(bl_grid.exact(e, Xh, fh, 1e-6)) if e.free_symbols else False))
    signal.alarm(0)

def attempt(pkg, suite, case, seed, setting):
    with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as er:
        p = subprocess.Popen([sys.executable, "grid.py", "one", pkg, suite, case, str(seed), str(setting)], stdout=o, stderr=er, start_new_session=True); rc = p.wait()
        subprocess.run(["pkill", "-KILL", "-g", str(p.pid)])  # SISSO++ grandchild of a killed fit
        o.seek(0); er.seek(0); out, err = o.read().splitlines(), er.read()
    b = budget(suite)
    row = dict(suite=suite, case=case, seed=seed, method=pkg, budget=b, budget_raw=int(round(b * FACTOR)), host_factor=FACTOR, secs=None, secs_raw=None, exact=False, maxerr=None, heldout=None, expr=None, setting=setting)
    if suite == "new_forms": row |= dict(law=case.split("|")[0], lvl=float(case.split("|")[1]), noise_seed=seed)
    for l in out:
        if l.startswith("ROW "): row |= json.loads(l[4:])
    if rc == 0: return row
    oom = rc == -9 or any(x in err for x in ("MemoryError", "bad_alloc", "Unable to allocate", "Cannot allocate", "Memory allocation"))
    done_fit = row["secs_raw"] is not None
    status = ("cv_timeout" if pkg == "sissopp" and done_fit and "secs_cv" not in row else "check_timeout" if done_fit else "timeout") if rc == -signal.SIGALRM else "oom" if oom else "crash"
    if "status" in row: return row  # only a side column was cut off
    if status == "timeout": row |= dict(secs=b, secs_raw=row["budget_raw"])
    return row | dict(status=status, error=(err.strip().splitlines() or [""])[-1][-300:] if status == "crash" else None)

def job(pkg, suite, case, seed):
    for setting in SETTINGS[pkg]:
        r = attempt(pkg, suite, case, seed, setting)
        if r["status"] not in ("oom", "timeout"): break
    return r

path = lambda pkg, suite, tag="": f"results/grid_{pkg}_{suite}{tag}.jsonl"
load = lambda f: [json.loads(l) for l in open(f)]
def run(pkg, suite, limit=None):
    out = path(pkg, suite); done = {(r["case"], r["seed"]) for r in load(out)} if os.path.exists(out) else set()
    jobs = [k for k in keys(suite) if k not in done][:int(limit) if limit else None]
    with multiprocessing.pool.ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(out, "a") as f:
        for r in P.imap_unordered(lambda k: job(pkg, suite, *k), jobs): print(json.dumps(r), file=f, flush=True)
    report(pkg, suite)

def report(pkg, suite):
    import collections
    R = load(path(pkg, suite)); assert len({(r["case"], r["seed"]) for r in R}) == len(R) == len(keys(suite))
    print(pkg, suite, f"exact {sum(r['exact'] for r in R)}/{len(R)}", dict(collections.Counter(r["status"] for r in R)), "median secs", np.median([r["secs"] for r in R if r["secs"] is not None] or [np.nan]),
          *([f"BIC pick exact {sum(r.get('exact_bic', False) for r in R)}"] if pkg == "sissopp" else []))

def redo(pkg, suite, which):  # which = fail (rows that ended in oom / timeout) | cut (equation cut at 400 characters or not stored). Old file -> *_fixedlib.jsonl (sissopp: *_rung2.jsonl)
    import shutil
    out, old = path(pkg, suite), path(pkg, suite, "_rung2" if pkg == "sissopp" else "_fixedlib")
    if pkg == "sissopp": SETTINGS[pkg] = (1, 0)  # the rows redone here already ran out at rung 2, same limits
    if not os.path.exists(old): shutil.copy(out, old)
    bad = (lambda r: r["status"] in ("oom", "timeout") and ("setting" not in r or r["setting"] != SETTINGS[pkg][-1])) if which == "fail" else (lambda r: r["status"] == "check_timeout" or len(r["expr"] or "") == 400)
    R = load(out); keep = [r for r in R if not bad(r)]; gone = {(r["case"], r["seed"]): r for r in R if bad(r)}
    with open(out, "w") as f: f.writelines(json.dumps(r) + "\n" for r in keep)
    run(pkg, suite)
    if which == "cut":  # same seeds and settings: verdict and maxerr must match
        for r in load(out):
            o = gone.get((r["case"], r["seed"]))
            if o and not (r["exact"] == o["exact"] and (o["maxerr"] is None or r["maxerr"] is not None and np.isclose(r["maxerr"], o["maxerr"], rtol=1e-6, atol=1e-12))):
                print("DIFFER", pkg, suite, r["case"], r["seed"], o["exact"], o["maxerr"], o["status"], "->", r["exact"], r["maxerr"], r["status"], flush=True)

def classic_autofeat():  # the 200 uncut autofeat rows of fm_classic.jsonl (origin/bl-ref) are carried over, the 40 cut ones rerun
    old = {(f"{r['target']}|{r['noise']}", r["seed"]): r for r in map(json.loads, subprocess.check_output(["git", "show", "origin/bl-ref:results/fm_classic.jsonl"], text=True).splitlines()) if r["method"] == "autofeat"}
    assert set(old) == set(keys("classic")); cut = [k for k, r in old.items() if len(r["expr"]) == 400]; assert len(cut) == 40
    with multiprocessing.pool.ThreadPool(4) as P: new = dict(zip(cut, P.map(lambda k: job("autofeat", "classic", *k), cut)))
    for k, o in old.items():
        if k in new: print(*k, "DIFFER" if new[k]["exact"] != o["recovered"] else "same", new[k]["status"]); continue
        X, _, _, Xh, fh = data("classic", *k); set_syms(X); e = parse(o["expr"])
        new[k] = dict(suite="classic", case=k[0], seed=k[1], method="autofeat", budget=120, secs=round(o["secs"], 2), exact=o["recovered"], maxerr=maxerr(e, Xh, fh), heldout=heldout(e, Xh, fh), expr=o["expr"], setting=2, status="ok", source="fm_classic (origin/bl-ref); secs from that host")
    with open(path("autofeat", "classic"), "w") as f: f.writelines(json.dumps(new[k]) + "\n" for k in keys("classic"))
    report("autofeat", "classic")

def backfill(pkg, suite):  # held-out error (and the new_forms fields) for rows that were not rerun
    out = path(pkg, suite); R = load(out); K = {}
    for r in R:
        if suite == "new_forms": r |= dict(law=r["case"].split("|")[0], lvl=float(r["case"].split("|")[1]), noise_seed=r["seed"])
        if "heldout" in r: continue
        r["heldout"] = None
        if r["expr"] and r["status"] in ("ok", "empty"):
            X, _, _, Xh, fh = data(suite, r["case"], r["seed"]); set_syms(X); assert len(r["expr"]) != 400; r["heldout"] = heldout(parse(r["expr"]), Xh, fh)
    with open(out, "w") as f: f.writelines(json.dumps(r) + "\n" for r in R)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(*sys.argv[2:5], int(sys.argv[5]), None if sys.argv[6] == "None" else int(sys.argv[6]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
