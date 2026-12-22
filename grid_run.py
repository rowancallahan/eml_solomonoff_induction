"""Missing grid cells: Operon / gplearn, adapters and exact checks of the existing suites.
usage: python grid_run.py PACKAGE SUITE   (4 processes, resumable) -> results/grid_PACKAGE_SUITE.jsonl
Fit cap: BUDGET s wall (SIGALRM kill at BUDGET + 10); 1 thread.
Operon: final pick = operon_pick.pick (branch grid-audit: MDL at the noise sd estimated from the best front member) on the stored Pareto front; side columns *_bic, *_sd1 (MDL at sd = 1).
Constants stored with %.17g. Budget 120 s x host_factor,
host_factor = wall time of `rand_like.py fair_term 109` under 4-way load / 20.3 s (start: median of 4; then hourly; v2 is only a timing probe, output discarded). srbench: srbench.one (its own BUDGET + 5 cap)."""
import os, re, sys, json, signal, subprocess, time, itertools, threading, multiprocessing.pool
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
SKIP = ("N05", "N06", "N11", "N18", "N26"); SIZE = dict(poisson=48, new_forms=210, fair_term=120, random=102, srbench0=54, srbench1=54)

def jobs(suite):  # (case, seed, index): index = rand_like cell index (= the Operon seed of the existing rows)
    if suite == "poisson":
        import bench_poisson as BP; J = [(f"{n}|{N}", s, 0) for n in BP.T for N in (100, 1000) for s in range(3)]
    elif suite == "new_forms":
        import new_forms as NF, bench_classic as BC; J = [(f"{n}|{l}", s, i) for i, (n, l, s) in enumerate(itertools.product(NF.NEW, BC.LVL, (0, 1, 2))) if n[:3] not in SKIP]
    elif suite == "fair_term":
        import bench_classic as BC; J = [(n, s, i) for i, (n, s) in enumerate(itertools.product(BC.T, (0, 1, 2)))]
    elif suite == "random":
        import rand_base as B; J = [(r["suite"], r["seed"], 0) for r in B.subset()]
    else:
        import srbench as S; J = [(n, 0, 0) for n in S.SUBSET]
    assert len(J) == SIZE[suite] and len(set(j[:2] for j in J)) == len(J) and all(j[1] < 900_000 for j in J), (suite, len(J))
    return J

def data(suite, case, seed, i):  # -> dict for rand_base.score (poisson: ft = noiseless mean on the test set)
    import rand_base as B, bench_rand as BR
    if suite == "poisson":
        import bl_grid as G; X, y, Xc, fc, *_ = G.data(suite, case, seed); return dict(X=X, y=y, Xt=Xc, ft=fc)
    if suite == "random": return (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed)
    return B.like(suite, i)

def check(suite, D, e):  # -> exact, maxerr
    import rand_base as B
    strict, err, n = B.score(e, D)
    if suite == "poisson":
        import bl_grid as G; return G.exact(e, D["Xt"], D["ft"], 1e-6), err
    return bool(strict and n <= B.nroots(D)), err

CRIT = "bayesian_information_criterion"

def operon(X, y, seed, raw):  # rand_base.operon unchanged except the selection criterion -> selected expression, fitted regressor
    import pyoperon.sklearn as ps, rand_base as B
    orig, made = ps.SymbolicRegressor, []
    ps.SymbolicRegressor = lambda **kw: made.append(orig(model_selection_criterion=CRIT, **kw)) or made[-1]
    B.BUDGET = raw; e = B.operon(X, y, seed)[0]; o, = made
    best = min(o.pareto_front_, key=lambda m: m[CRIT]); assert o.model_selection_criterion == CRIT and o.get_model_string(o.model_, 17) == o.get_model_string(best["tree"], 17)
    return e, o

def g17(o, tree):  # infix with every constant in %.17g (integral ones keep ".0" so that sympy still refits them)
    num = lambda m: (lambda t: t if "." in t or "e" in t else t + ".0")("%.17g" % float(m[0]))
    return re.sub(r"\d+\.\d+", num, o.get_model_string(tree, 40))

def picks(suite, D, row):  # headline = operon_pick on the front; BIC and sd = 1 picks as side columns (the check refits the constants)
    import operon_pick as OP, rand_base as B, sympy as sp
    front = row["front"]; P = OP.pick(D["X"], D["y"], front); loc = {f"X{j + 1}": v for j, v in enumerate(B.SYM(D["X"].shape[1]))}; out = dict(sd=P["sd"], lost=P["lost"])
    for tag, k in (("", P["mdl"]), ("_bic", min(range(len(front)), key=lambda k: front[k]["bic"])), ("_sd1", min(range(len(front)), key=lambda k: front[k]["mdl"]))):
        e = sp.sympify(front[k]["expr"], locals=loc); ok, err = check(suite, D, e) if e.free_symbols else (False, None)
        out |= {"pick" + tag: k, "exact" + tag: ok, "maxerr" + tag: err, "expr" + tag: front[k]["expr"]}
        if not tag: out["status"] = "ok" if e.free_symbols else "empty"
    return out | dict(select="mdl_sdhat")

def one(pkg, suite, case, seed, i):
    import rand_base as B, bl_grid as G, numpy as np; np.seterr(all="ignore")
    D = data(suite, case, seed, i); F = float(os.environ.get("HOST_FACTOR", 1)); raw = round(int(os.environ["BUDGET"]) * F); signal.alarm(raw + 10); t = time.time()
    if pkg == "operon": e, o = operon(D["X"], D["y"], i if suite in ("new_forms", "fair_term") else seed, raw)
    else: e = G.m_gplearn(D["X"], D["y"])[0]
    secs = time.time() - t; signal.alarm(0); out = dict(secs=round(secs / F, 1), expr=str(e), status="ok" if e.free_symbols else "empty")
    if pkg == "gplearn": print(json.dumps(out), flush=True); ok, err = check(suite, D, e); print(json.dumps(out | dict(exact=ok and out["status"] == "ok", maxerr=err))); return
    out |= dict(secs_raw=round(secs, 1), host_factor=round(F, 3), front=[dict(expr=g17(o, m["tree"]), length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m[CRIT]), mdl=float(m["minimum_description_length"])) for m in o.pareto_front_])
    print(json.dumps(out), flush=True)  # kept if a check below fails
    out |= picks(suite, D, out); print(json.dumps(out), flush=True)
    import sympy as sp
    loc = {f"X{j + 1}": v for j, v in enumerate(B.SYM(D["X"].shape[1]))}; P = [sp.sympify(m["expr"], locals=loc) for m in out["front"]]
    print(json.dumps(out | dict(front_exact=out["exact"] or any(q.free_symbols and check(suite, D, q)[0] for q in P))))

def is_empty(name, model):  # srbench: no column of the problem appears in the model
    import srbench as S; return not any(re.search(rf"\b{v}\b", model) for v in S.load(name, 0, 0)[6])

def solved(truth, model):  # srbench.solved, but a check process that dies counts as unsolved (srbench.py blocks on q.get() for ever)
    import srbench as S, multiprocessing as mp
    q = mp.Queue(); p = mp.Process(target=S.check, args=(truth, model, q)); p.start(); p.join(S.SIMP)
    if p.is_alive(): p.terminate(); return None, None
    return tuple(q.get()) if p.exitcode == 0 else (None, None)

def go(job):
    pkg, suite, case, seed, i = job; budget = int(os.environ["BUDGET"]); srb = suite.startswith("srbench")
    cmd = [sys.executable, "grid_run.py", "srb", pkg, case, "0" if suite == "srbench0" else "0.01"] if srb else [sys.executable, "grid_run.py", "one", pkg, suite, case, str(seed), str(i)]
    p = subprocess.run(["timeout", str(3 * budget + 900), *cmd], capture_output=True, text=True); lines = p.stdout.strip().splitlines()
    row = dict(suite=suite, case=case, seed=seed, method=pkg, budget=budget, secs=None, exact=False, maxerr=None, expr="", status="ok")
    if srb and p.returncode == 0:
        r = json.loads(lines[-1]); row |= dict(secs=r["secs"], exact=bool(r["solved"]), expr=r["model"], status="empty" if r["empty"] else "ok", solved_clean=bool(r["solved_clean"]), check_timeout=r["solved"] is None, r2_test=r["r2_test"])
    elif lines: row |= json.loads(lines[-1])
    if p.returncode:
        timeout = p.returncode in (-signal.SIGALRM, 128 + signal.SIGALRM, 124) or "budget exceeded" in p.stderr
        row["status"] = ("score_timeout" if lines else "timeout") if timeout else ("score_crash" if lines else "crash")
        if row["secs"] is None: row["secs"] = budget + 10
        if not timeout: row["err"] = p.stderr[-300:]
    return row

def full_precision():  # str(program) rounds constants to 3 decimals: rebuild it from the node list, full() of gap_gplearn.py (branch report)
    from gplearn._program import _Program
    def full(prog):
        it = iter(prog.program)
        def walk():
            n = next(it)
            if isinstance(n, int): return f"X{n}"
            if isinstance(n, float): return "%.17g" % n
            return f"{n.name}({', '.join(walk() for _ in range(n.arity))})"
        return walk()
    _Program.__str__ = full

if __name__ == "__main__":
    if sys.argv[1] in ("one", "srb") and ("gplearn" in sys.argv): full_precision()
    if sys.argv[1] == "srb":  # srbench.one unchanged, gplearn printed at full precision
        import srbench as S; S.solved = solved; r = S.one(sys.argv[2], sys.argv[3], 0, float(sys.argv[4])); print(json.dumps(r | dict(empty=is_empty(sys.argv[3], r["model"])))); sys.exit()
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])); sys.exit()
    pkg, suite = sys.argv[1:3]; assert pkg in ("operon", "gplearn") and suite in SIZE
    os.environ["BUDGET"] = "600" if suite.startswith("srbench") else "120"
    path = f"results/grid_{pkg}_{suite}.jsonl"
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    todo = [(pkg, suite, *j) for j in jobs(suite) if j[:2] not in done][:int(os.environ.get("LIMIT", 10 ** 6))]

    def cal(why):
        t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], capture_output=True, check=True); return time.time() - t

    def set_factor(secs, why):
        F = sorted(secs)[len(secs) // 2 - 1:len(secs) // 2 + 1] if len(secs) % 2 == 0 else [secs[len(secs) // 2]] * 2
        F = sum(F) / 2 / 20.3; assert .3 < F < 5, (F, secs); os.environ["HOST_FACTOR"] = str(F)
        print(suite, why, "host factor", round(F, 3), flush=True)
        with open("results/grid_operon_bic_cal.jsonl", "a") as c: print(json.dumps(dict(suite=suite, time=time.strftime("%F %T"), why=why, secs=[round(v, 2) for v in secs], host_factor=round(F, 3))), file=c)

    lock, last = threading.Lock(), [time.time()]
    def run(job):
        with lock:
            due = pkg == "operon" and time.time() - last[0] > 3600
            if due: last[0] = time.time()
        if due: set_factor([cal("hourly")], "hourly")
        return go(job)

    with multiprocessing.pool.ThreadPool(4) as P, open(path, "a") as f:
        if pkg == "operon" and todo: set_factor(P.map(cal, ["start"] * 4, chunksize=1), "start")
        for r in P.imap_unordered(run, todo): print(json.dumps(r), file=f, flush=True)
