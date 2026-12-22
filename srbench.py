"""SRBench ground-truth problems (PMLB Feynman 119 + Strogatz 14) x {macro (ours), operon, bms, gplearn}.
usage: python srbench.py fetch | run METHODS SEEDS NOISES [filter] >> results/srb_run.jsonl | table
Protocol (SRBench): y += noise * rms(y) * N(0,1); 75/25 split; solved = sympy simplify(true - model) or (true/model) is constant
after rounding all Floats to 3 decimals; accurate = R^2 > 0.999 on the (noisy, as in SRBench) test split.
Deviations (documented in notes/srbench.md): N = 1000 sampled rows (SRBench: 10000), one wall-clock budget per run, 1 thread."""
import os, sys, re, signal, json, time, subprocess, multiprocessing as mp, multiprocessing.pool, urllib.request, numpy as np, pandas as pd, sympy as sp
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
RAW, N, BUDGET, SIMP = "data/srbench_raw", 1000, float(os.environ.get("BUDGET", 30)), 60
V2_DIR = os.environ.get("V2_DIR", "/tmp/claude-0/s/070401795575/scratchpad/v2")
BMS_DIR = os.environ.get("BMS_DIR", "/tmp/claude-0/s/070401795575/scratchpad/ext/bms_orig")
NAMES = open("data/srbench_names.txt").read().split()
FEY = [n for n in NAMES if n.startswith("feynman")]; SUBSET = FEY[::3] + [n for n in NAMES if n.startswith("strogatz")]
FN = dict(sqrt=sp.sqrt, exp=sp.exp, sin=sp.sin, cos=sp.cos, tan=sp.tan, tanh=sp.tanh, ln=sp.log, log=sp.log, cot=sp.cot,
          arcsin=sp.asin, arccos=sp.acos, arctan=sp.atan, pi=sp.pi)

def fetch():
    for n in NAMES:
        os.makedirs(f"{RAW}/{n}", exist_ok=True)
        for f, host in ((f"{n}.tsv.gz", "media"), ("metadata.yaml", "raw")):
            if not os.path.exists(f"{RAW}/{n}/{f}"):
                urllib.request.urlretrieve(f"https://{host}.githubusercontent.com/{'media/' if host == 'media' else ''}EpistasisLab/pmlb/master/datasets/{n}/{f}", f"{RAW}/{n}/{f}")

def load(name, noise, seed):  # X, y (noisy), yclean, truth (sympy over the column symbols), symbols
    d = pd.read_csv(f"{RAW}/{name}/{name}.tsv.gz", sep="\t"); d = d.sample(min(N, len(d)), random_state=seed); cols = [c for c in d.columns if c != "target"]; X, f = d[cols].values, d["target"].values
    rng = np.random.default_rng(seed); y = f + noise * np.sqrt(np.mean(f ** 2)) * rng.standard_normal(len(f))
    syms = {c: sp.Symbol(c) for c in cols}; line = re.findall(r"^ {4}\S+\s*=\s*(.*)$", open(f"{RAW}/{name}/metadata.yaml").read(), re.M)[0]
    truth = sp.sympify(line.replace("^", "**"), locals=FN | syms); tf = sp.lambdify([syms[c] for c in cols], truth, "numpy")
    assert np.abs(tf(*X.T) - f).max() < 1e-2 * np.abs(f).max(), (name, line)  # parsed formula reproduces the PMLB target
    k = int(len(f) * .75); return X[:k], y[:k], X[k:], y[k:], f[k:], truth, [syms[c] for c in cols]

def rnd(e): return e.xreplace({a: sp.Float(round(float(a), 3)) for a in e.atoms(sp.Float)})
def clean(e):  # float hygiene, applied to every method: |c| < 1e-8 -> 0, c within 1e-6 of an integer -> that integer
    return e.xreplace({a: sp.Integer(round(float(a))) for a in e.atoms(sp.Float) if abs(float(a)) < 1e-8 or abs(float(a) - round(float(a))) < 1e-6})
def check(truth, model, q):  # SRBench criterion; runs in a child process so a hung simplify can be killed
    q.put([bool(sp.simplify(rnd(truth - m)).is_constant()) or bool(sp.simplify(rnd(truth / m)).is_constant()) for m in (model, clean(model))])
def solved(truth, model):  # (strict SRBench, with float hygiene); None = simplify timeout (counted as unsolved)
    q = mp.Queue(); p = mp.Process(target=check, args=(truth, model, q)); p.start(); p.join(SIMP)
    if p.is_alive(): p.kill(); p.join(); return None, None  # kill, not terminate: a process that loaded Julia blocks SIGTERM, and the child inherits that
    return (None, None) if p.exitcode else q.get()  # a crashed sympy child (nonzero exit) leaves the queue empty: unsolved, keep the model

# ---- methods: (X, y, p, symbols) -> (sympy model over `s`, predict fn) ----
def m_macro(X, y, s):
    import macro_eml as M
    d = M.posterior(X, y)[0]; th = iter(d["z"][1 + len(d["cols"]):]); z = d["z"]
    def ex(e):
        if e[0] == "x": return s[e[1]]
        if e[0] == "cx": return next(th) * s[e[1]]
        if e[0] == "ix": return sp.I * next(th) * s[e[1]]
        if e[0] == "i": return sp.I
        U = dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos,
                 add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b)
        return U[e[0]](*[ex(c) for c in e[1:]])
    eta = z[0]
    for j, col in enumerate(d["cols"]):  # col = (kind, G); constants consumed in depth-first order, like macro_eml.evcol
        g = ex(col[1]); g = g if col[0] == "id" else sp.log(g) if col[0] == "ln" else sp.log(g + next(th))
        eta = eta + z[1 + j] * sp.re(sp.expand_complex(g)) if g.has(sp.I) else eta + z[1 + j] * g
    e = sp.exp(eta) if d["link"] == "log" else eta
    pred = lambda Xt: M.mean(d["cols"], z, d["link"], Xt)
    assert np.allclose(sp.lambdify(s, e, "numpy")(*X[:50].T), pred(X[:50]), rtol=1e-6)  # the sympy model is the fitted model
    return e, pred

def m_operon(X, y, s):
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30,
                          optimizer_iterations=10, max_evaluations=10 ** 9, max_time=int(BUDGET), n_threads=1, random_state=0).fit(X, y)
    loc = {f"X{j + 1}": v for j, v in enumerate(s)} | dict(sqrt=sp.sqrt, log=sp.log, exp=sp.exp, sin=sp.sin, cos=sp.cos, square=lambda a: a ** 2)
    return sp.sympify(o.get_model_string(o.model_, 6).replace("^", "**"), locals=loc), o.predict

def m_bms(X, y, s):
    sys.path[:0] = [BMS_DIR, BMS_DIR + "/Prior"]; from bms import BMS
    p = X.shape[1]; cols = [f"x{j + 1}" for j in range(p)]; npar = {1: 10, 2: 10, 3: 3, 4: 8, 5: 10, 6: 10, 7: 10, 8: 10, 9: 9}[p]
    b = BMS(pd.DataFrame(X, columns=cols), pd.Series(y), npar=npar, seed=0, quiet=True); b.sample(max_time=BUDGET, quiet=True)
    t = b.mdl_model; loc = dict(zip(cols, s)) | {k: sp.Float(v) for k, v in list(t.par_values.values())[0].items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=sp.gamma)
    return sp.sympify(t.pr(show_pow=True), locals=loc), lambda Xt: np.asarray(t.predict(pd.DataFrame(Xt, columns=cols)), float)

def m_gplearn(X, y, s):
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function
    ex = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1); t0 = time.time()
    g = SymbolicRegressor(population_size=1000, generations=1, function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", ex), parsimony_coefficient=1e-3,
                          warm_start=True, random_state=0, n_jobs=1)
    while time.time() - t0 < BUDGET: g.fit(X, y); g.set_params(generations=g.generations + 1)
    loc = {f"X{j}": v for j, v in enumerate(s)} | dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b,
                                                      sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.log(sp.Abs(a)), sin=sp.sin, cos=sp.cos, exp=sp.exp)
    return sp.sympify(str(g._program), locals=loc), g.predict

def m_v2(X, y, s):  # graph model v2 (origin/fast-path, files copied to V2_DIR, not committed here): domain rule = higher marginal likelihood of normal / lognormal
    sys.path.insert(0, V2_DIR); import bench_unified as U
    _, d = U.fit(X, y, "normal"); st = d["st"]
    return sp.sympify(U.equation(st, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(s)}), lambda Xt: U.pred(st, Xt)

V2B_DIR = os.environ.get("V2B_DIR", "/tmp/claude-0/s/070401795575/scratchpad/v2b")  # origin/graph-v2 fbadc8b: graph_eml.py, bench_unified.py, bench_suites.py
INFO = {}  # v2b fit diagnostics, copied into the row
def m_v2b(X, y, s):
    sys.path.insert(0, V2B_DIR); import bench_unified as U, bench_suites as BS
    g, d = U.fit(X, y, "normal"); st = d["st"]; INFO.update({k: np.asarray(g[k]).tolist() for k in ("expanded", "deep_mass", "sweeps", "n_scored", "secs")})
    return sp.sympify(BS.equation(st, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(s)}), lambda Xt: U.pred(st, Xt)

def m_pysr(X, y, s):  # same settings as rand_base.py (origin/rand-bench-2): serial, deterministic, maxsize 30, same operators as operon
    from pysr import PySRRegressor
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=BUDGET,
                      parallelism="serial", deterministic=True, random_state=0, print_precision=17, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull")
    m.fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])])
    INFO["front"] = [dict(expr=str(r.equation), loss=float(r.loss), complexity=int(r.complexity)) for r in m.equations_.itertuples()]  # the whole Pareto front, full precision
    loc = {f"x{j + 1}": v for j, v in enumerate(s)} | dict(square=lambda a: a ** 2)
    return sp.sympify(m.get_best()["equation"], locals=loc), m.predict

OPICK_DIR = os.environ.get("OPICK_DIR", "/tmp/claude-0/s/070401795575/scratchpad/ga")  # operon_pick.py from origin/grid-audit
def m_operon_full(X, y, s):  # generations = 1e6 (uses the whole budget); whole Pareto front stored (17 digits); final pick = pyoperon MDL at the sd of the best front member (operon_pick.pick)
    from pyoperon.sklearn import SymbolicRegressor
    sys.path.insert(0, OPICK_DIR); import operon_pick
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10,
                          max_evaluations=10 ** 9, generations=10 ** 6, max_time=int(BUDGET), n_threads=1, random_state=0).fit(X, y)
    F = [dict(expr=o.get_model_string(m["tree"], 17), length=int(m["length"]), mse=float(m["mean_squared_error"])) for m in o.pareto_front_]; pk = operon_pick.pick(X, y, o.pareto_front_)
    INFO.update(front=F, pick_mdl=pk["mdl"], pick_length=pk["length"], sd=pk["sd"])
    xs = [sp.Symbol(f"X{j + 1}") for j in range(X.shape[1])]; loc = dict(zip([str(v) for v in xs], s)) | dict(sqrt=sp.sqrt, log=sp.log, exp=sp.exp, sin=sp.sin, cos=sp.cos, square=lambda a: a ** 2)
    e = sp.sympify(F[pk["mdl"]]["expr"].replace("^", "**"), locals=loc); g = sp.lambdify(s, e, "numpy")
    return e, lambda Xt: np.broadcast_to(np.asarray(g(*Xt.T), float), (len(Xt),))

CODE = dict(v2="graph-v2 origin/fast-path 473bdb0", v2b="graph-v2 fbadc8b")
METH = dict(pysr=m_pysr, operon_full=m_operon_full, v2b=m_v2b, v2=m_v2, macro=m_macro, operon=m_operon, bms=m_bms, gplearn=m_gplearn)
r2 = lambda y, mu: 1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2)

def struct(model, Xt, ft, syms):  # the returned structure with every Float free, refit to the noiseless target (LM): matches to 1e-6 relative? (bench_classic.refit_sympy + gamma for BMS)
    import scipy.special, bench_classic as BC
    from scipy.optimize import least_squares
    consts = sorted(model.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(consts) + 1}")
    g = sp.lambdify([cs, syms], model.subs(dict(zip(consts, cs))), [{"gamma": scipy.special.gamma}, "numpy"])
    with np.errstate(all="ignore"):
        res = lambda k: np.broadcast_to(np.asarray(g(list(k) + [0], list(Xt.T)), float), ft.shape) - ft
        k0 = [float(c) for c in consts]; ok = bool(consts) and np.all(np.isfinite(res(k0)))
        mu = res(least_squares(res, k0, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=5000).x if ok else k0) + ft
    return BC.close(mu, ft)

def one(method, name, seed, noise):
    X, y, Xt, yt, ft, truth, s = load(name, noise, seed); t = time.time()
    signal.signal(signal.SIGALRM, lambda *a: sys.exit("budget exceeded")); signal.alarm(int(BUDGET) + (150 if method == "pysr" else 5))  # same wall-clock cap for every method (PySR: +150 s for Julia start-up / compilation, which is inside its `secs`)
    model, pred = METH[method](X, y, s); secs = time.time() - t; signal.alarm(0)
    mu = np.nan_to_num(np.asarray(pred(Xt), float), nan=0, posinf=0, neginf=0)
    return dict(method=method, problem=name, seed=seed, noise=noise, p=len(s), secs=round(secs, 1), budget=BUDGET, code=CODE.get(method), info=INFO or None, model=str(model), truth=str(truth),
                r2_test=r2(yt, mu), r2_clean=r2(ft, mu), acc=bool(r2(yt, mu) > .999)) | dict(zip(("solved", "solved_clean"), solved(truth, model))) | dict(struct=struct(model, Xt, ft, s))

def diag(name):  # v2b: the noise-0 MAP structure re-scored on the noisy data vs the noisy MAP; search miss | prior miss | likelihood miss (as paper-benchmarks diagnose.py)
    sys.path.insert(0, V2B_DIR); import bench_unified as U
    X, y0 = load(name, 0, 0)[:2]; y1 = load(name, .01, 0)[1]; s0 = U.fit(X, y0, "normal")[0]["st"]; r1 = U.fit(X, y1, "normal")[0]; s1, m = r1["st"], r1["m"]
    t = m.polish(m.state(s0.top, s0.items())); info = lambda s: dict(key=U.key(s), lp=round(s.lp, 2), lev=round(s.lev, 2), lpr=round(s.lpr, 2))
    return dict(problem=name, noise0_map=info(s0), noisy_map=info(s1), noise0_structure_on_noisy=info(t), same=U.key(t) == U.key(s1),
                cls="same" if U.key(t) == U.key(s1) else "search" if t.lp > s1.lp else "prior" if t.lev > s1.lev else "likelihood")

def table():
    R = pd.DataFrame([json.loads(l) for f in os.listdir("results") if f.startswith("srb_") for l in open(f"results/{f}")])
    R = R[R.problem.isin(SUBSET) & (R.seed == 0)]  # 120 s and 600 s rows are separate groups (budget column)
    R = R.drop_duplicates(["method", "problem", "noise", "budget"], keep="last")  # the reduced scope
    ok = R.r2_clean > .9999  # guard: a huge fitted coefficient can make truth/model round to a "constant"
    R["sol"] = (R.solved.fillna(False) & ok).astype(float); R["solc"] = (R.solved_clean.fillna(False) & ok).astype(float); R["acc"] = R.acc.astype(float); R["err"] = R.error.notna() if "error" in R else False; R["grp"] = np.where(R.problem.str.startswith("feyn"), "feynman", "strogatz")
    print(R.groupby(["method", "budget", "noise"]).agg(runs=("sol", "size"), solution_rate=("sol", "mean"), solution_clean=("solc", "mean"), accuracy_rate=("acc", "mean"), secs=("secs", "mean"), no_result=("err", "sum")).round(3).reset_index().to_markdown(index=False))
    print(R.groupby(["method", "budget", "grp"]).agg(runs=("sol", "size"), solution_rate=("sol", "mean"), solution_clean=("solc", "mean"), accuracy_rate=("acc", "mean")).round(3).reset_index().to_markdown(index=False))

def table600():  # 600 s rows (v2b: 120 s on the 19 solved, 600 / 1800 s on the rest), strict (guarded: r2_clean > .9999) vs struct vs R2; also problems only PySR / only v2b solve
    L = lambda f: [json.loads(l) for l in open(f)]; R = pd.DataFrame(sum([L(f"results/{f}") for f in os.listdir("results") if f.startswith("srb_") and "host" not in f and "run601" not in f], []))
    St = pd.DataFrame(sum([L(f"results/{f}") for f in os.listdir("results") if f.startswith("srbstruct_")], [])).drop_duplicates(["method", "problem", "noise", "budget"], keep="last")
    R = R[R.problem.isin(SUBSET) & (R.seed == 0) & R.model.notna()].drop_duplicates(["method", "problem", "noise", "budget"], keep="last").merge(St, on=["method", "problem", "noise", "budget"], how="left", suffixes=("", "_s"))
    R["strict"] = R.solved.fillna(False) & (R.r2_clean > .9999); R["clean"] = R.solved_clean.fillna(False) & (R.r2_clean > .9999); R["struct"] = R.struct.fillna(False).astype(bool)
    v = R[(R.method == "v2b") & (R.noise == 0)].sort_values("budget").drop_duplicates("problem", keep="last"); v = v.assign(method="v2b_mixed"); R = pd.concat([R[R.budget >= 600], v])
    g = R.groupby(["noise", "method"]).agg(n=("strict", "size"), strict=("strict", "sum"), clean=("clean", "sum"), struct=("struct", "sum"), acc=("acc", "sum"), med_s=("secs", "median")); print(g.to_markdown())
    p, q = (R[(R.method == m) & (R.noise == 0)].set_index("problem").strict for m in ("pysr", "v2b_mixed")); print("only PySR:", sorted(p[p & ~q.reindex(p.index).fillna(False)].index), "only v2b:", sorted(q[q & ~p.reindex(q.index).fillna(False)].index))

def published():  # SRBench 2021 (v2.0) published ground-truth results (not rerun): 130 problems, 10k rows, 8 h budget, 10 seeds; PySR is not in that file
    P = pd.read_csv("results/srbpub_published_2021.csv"); P["s"], P["a"] = P.solution_rate * P.runs, P.accuracy_rate * P.runs
    g = P[P.algorithm.isin(["Operon", "gplearn", "AIFeynman", "DSR", "GP-GOMEA", "AFP_FE"])].groupby(["algorithm", "target_noise"])[["s", "a", "runs"]].sum()
    print((g[["s", "a"]].div(g.runs, axis=0)).round(3).rename(columns=dict(s="solution_rate", a="accuracy_rate")).reset_index().to_markdown(index=False))

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fetch": fetch()
    elif c == "table": table(); published()
    elif c == "table600": table600()
    elif c == "struct":  # python srbench.py struct IN.jsonl > OUT.jsonl : add `struct` to stored rows (re-parses `model`, refits on the noiseless test split)
        for l in open(sys.argv[2]):
            r = json.loads(l)
            if r.get("model") and r["problem"] in SUBSET:
                X, y, Xt, yt, ft, truth, s = load(r["problem"], r["noise"], r["seed"])
                print(json.dumps(dict(method=r["method"], problem=r["problem"], noise=r["noise"], budget=r["budget"], struct=struct(sp.sympify(r["model"], locals={str(v): v for v in s} | FN), Xt, ft, s))), flush=True)
    elif c == "final1":  # python srbench.py final1 grid_final1_all_0.jsonl > results/srb_final1_600.jsonl : grid_all.py rows -> srbench rows (strict guarded by r2_clean > .9999, struct, acc)
        for l in open(sys.argv[2]):
            r = json.loads(l); name, z = r["case"].split("@"); X, y, Xt, yt, ft, truth, s = load(name, float(z), 0); model = sp.sympify(r["model"], locals={str(v): v for v in s} | FN)
            print(json.dumps(dict(method="final1", code=r["code"], problem=name, seed=0, noise=float(z), budget=r["budget"], secs=r["secs"], wall=r["wall"], measured_host_factor=r["measured_host_factor"], host_factor_used=r["host_factor"],
                                  status=r["status"], p=r["p"], model=r["model"], truth=r["truth"], r2_test=r["r2_test"], r2_clean=r["r2_clean"], acc=bool(r["r2_test"] > .999), solved=r["eq.solved"], solved_clean=r["eq.solved_clean"],
                                  strict=bool(r["eq.solved"] and r["r2_clean"] > .9999), clean=bool(r["eq.solved_clean"] and r["r2_clean"] > .9999), struct=struct(model, Xt, ft, s),
                                  eq_exact_1e6=r.get("eq.exact"), rerun_after_driver_fault=False)), flush=True)
    elif c == "diag": print(json.dumps(diag(sys.argv[2])))
    elif c == "one": print(json.dumps(one(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))))
    elif c == "run":  # each run is its own process with a hard wall-clock cap (2 x budget + setup + simplify); a cap hit is logged as a failure
        ms, seeds, noises = sys.argv[2].split(","), [int(v) for v in sys.argv[3].split(",")], [float(v) for v in sys.argv[4].split(",")]
        names = open(sys.argv[5][1:]).read().split() if sys.argv[5:6] and sys.argv[5][0] == "@" else SUBSET if sys.argv[5:] == ["subset"] else NAMES  # SUBSET: every 3rd Feynman problem + all Strogatz
        jobs = [(m, n, sd, nz) for sd in seeds for nz in noises for n in names for m in ms if len(sys.argv) < 6 or sys.argv[5] == "subset" or sys.argv[5][0] == "@" or re.search(sys.argv[5], n)]
        done = {(r["method"], r["problem"], r["seed"], r["noise"], r.get("budget")) for f in os.listdir("results") if f.startswith("srb_") for r in map(json.loads, open(f"results/{f}"))}
        def go(j):  # `timeout` kills the run at the cap (rc 124); any failure is logged as an error row, never swallowed
            out = subprocess.run(["timeout", str(int(BUDGET + 2 * SIMP + 200)), sys.executable, "srbench.py", "one", j[0], j[1], str(j[2]), str(j[3])], capture_output=True, text=True)
            if out.returncode == 0: return out.stdout.strip().splitlines()[-1]
            return json.dumps(dict(method=j[0], problem=j[1], seed=j[2], noise=j[3], budget=BUDGET, error="hard timeout" if out.returncode == 124 else "budget exceeded" if "budget exceeded" in out.stderr else out.stderr[-300:], acc=False, solved=False, secs=None))
        with mp.pool.ThreadPool(int(os.environ.get("JOBS", 4))) as P:
            for line in P.imap_unordered(go, [j for j in jobs if (*j, BUDGET) not in done]): print(line, flush=True)
