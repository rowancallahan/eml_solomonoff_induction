"""Baselines on the draws v2 has rows for. usage: SHARD=k/n python rand_base.py METHOD (pysr | operon | bms) [CELL N: indices 0, 3, .. < N of a rand_like cell = its noise seed 0] > OUT.jsonl     (python rand_base.py subset: print the draws)
Subset: well-specified draws of results/rand_{rand,classic}.jsonl, the first 17 of each function family in seed order (v2 overruns included).  BUDGET (env, default 60) s wall per draw, 1 thread; method name + budget if it is not 60.
Same criterion as v2 (bench_unified.check + the root count): the selected formula, with every float, one coefficient per additive term and an intercept refit to the noiseless f on Xt, matches to 1e-6;
no refit term ~ 0; sim_rand: no more additive terms than the truth (the fewer of the raw and the expanded formula).  front_strict: any member of the PySR Pareto front passes.
v2 is told the noise family; PySR / Operon minimise squared error, BMS assumes Gaussian noise."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, collections, numpy as np, sympy as sp
from scipy.optimize import least_squares
BUDGET = int(os.environ.get("BUDGET", 60)); TAG = "" if BUDGET == 60 else str(BUDGET); FAMS = ("law", "sparse_lin", "lin_odd", "mult_log", "rational", "periodic"); WELL = ("normal", "hetero1", "hetero|f|", "lognormal", "poisson")
RAW = {}; LIMITS = [10 ** 9, 10 ** 6]  # RAW: the last fit's unparsed expression; LIMITS: Operon evaluations, generations
SYM = lambda p: sp.symbols([f"x{j + 1}" for j in range(p)], positive=True)
def subset(n=17):
    R = [json.loads(l) for s in ("classic", "rand") for l in open(f"results/rand_{s}.jsonl")]; R = sorted((r for r in R if r["noise_family"] in WELL and (r["fam"] != "law" or r["suite"] == "rand_classic")), key=lambda r: r["seed"])
    return [r for f in FAMS for r in [r for r in R if r["fam"] == f][:n]]
def pysr(X, y, seed):
    from pysr import PySRRegressor
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=BUDGET, parallelism="serial", deterministic=True, random_state=seed % 10 ** 6,
                      progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull", print_precision=17); m.fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])]); RAW.clear(); RAW.update(expr=m.get_best()["equation"], front=[dict(expr=r.equation, loss=float(r.loss), complexity=int(r.complexity)) for r in m.equations_.itertuples()])
    loc = {f"x{j + 1}": s for j, s in enumerate(SYM(X.shape[1]))} | dict(square=lambda a: a ** 2); return [sp.sympify(e, locals=loc) for e in [m.get_best()["equation"], *m.equations_["equation"]]]
def operon(X, y, seed):  # -> [selected (operon_pick: MDL at the estimated noise sd), *Pareto front]; bic_index: pyoperon's BIC pick
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=LIMITS[0], generations=LIMITS[1], max_time=BUDGET, n_threads=1, random_state=seed, model_selection_criterion="bayesian_information_criterion").fit(X, y)
    S = lambda t: o.get_model_string(t, 17); F = [dict(expr=S(r["tree"]), length=r["length"], mse=float(r["mean_squared_error"]), bic=float(r["bayesian_information_criterion"])) for r in o.pareto_front_]
    assert S(o.model_) == min(F, key=lambda r: r["bic"])["expr"], "BIC selection not in effect"
    import operon_pick as OP; q = OP.pick(X, y, o.pareto_front_); RAW.clear(); RAW.update(expr=F[q["mdl"]]["expr"], stats=o.stats_, front=F, mdl_index=q["mdl"], bic_index=[r["expr"] for r in F].index(S(o.model_)), mdl_sd=q["sd"]); return [sp.sympify(e, locals={f"X{j + 1}": s for j, s in enumerate(SYM(X.shape[1]))}) for e in [RAW["expr"], *(r["expr"] for r in F)]]
def bms(X, y, seed):  # bitbucket.org/rguimera/machine-scientist in BMS_DIR; prior file: smallest nv >= p (39 beyond that), then the largest np <= 10
    import pandas as pd; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; from bms import BMS, available_priors
    p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; A = available_priors(d + "/Prior"); nv = min((a[0] for a in A if a[0] >= p), default=39); pr = max((a for a in A if a[0] == nv and (a[1] <= 10 or p > 39)), key=lambda a: a[1]); n = min(pr[1], 10)
    b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=n, prior_par=pr[3], seed=seed, quiet=True); b.sample(max_time=BUDGET, quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]
    loc = dict(zip(c, SYM(p))) | {k: sp.Float(v) for k, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=sp.gamma); return [sp.sympify(t.pr(show_pow=True), locals=loc)]
def score(e, D):  # -> strict, max rel. error after the refit, number of additive terms
    p = D["X"].shape[1]; xs = SYM(p); f = D["ft"]; terms = [t for t in sp.Add.make_args(e) if t.free_symbols]; n = min(len(terms), sum(bool(t.free_symbols) for t in sp.Add.make_args(sp.expand(e))))
    cs = sorted({c for t in terms for c in t.atoms(sp.Float)}, key=str); k = sp.symbols(f"k0:{len(cs) + 1}"); g = sp.lambdify([k, xs], [t.subs(dict(zip(cs, k))) for t in terms], "numpy"); X = D["Xt"].T; m = len(terms)
    if not terms: return False, None, 0
    F = lambda th: np.array([np.broadcast_to(np.asarray(v, float), f.shape) for v in g([*th, 0], X)]); lin = lambda A: np.linalg.lstsq(np.c_[np.ones(len(f)), A.T], f, rcond=None)[0]
    k0 = np.array([float(c) for c in cs]); A = F(k0)
    if not np.isfinite(A).all(): return False, None, n
    s = np.abs(f).max(); res = lambda v: np.nan_to_num((v[0] + v[1:1 + m] @ F(v[1 + m:]) - f) / s, nan=1e3, posinf=1e3, neginf=-1e3); v = np.r_[lin(A), k0]
    if len(k0): v = least_squares(res, v, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000).x
    err = float(np.abs(res(v)).max()); sz = np.abs(v[1:1 + m]) * F(v[1 + m:]).std(1) / f.std(); return bool(err < 1e-6 and sz.min() > 1e-6), err, n
def like(cell, i): import rand_like as L; X, y, Xt, ft, _, me, _ = L.cell(cell, i); return dict(X=X, y=y, Xt=Xt, ft=ft, terms=me["terms"], truth=" + ".join(me["terms"]), meta=dict(seed=i, fam="law"))
def nroots(D): return np.inf if D["meta"]["fam"] == "law" else len(D["terms"])
if __name__ == "__main__":
    S = subset(); np.seterr(all="ignore")
    if sys.argv[1] == "subset": print(collections.Counter(r["fam"] for r in S), [(r["suite"], r["seed"]) for r in S]); sys.exit()
    import bench_rand as BR
    from bench_unified import shard, emit
    if len(sys.argv) > 2: S = [dict(suite=sys.argv[2], seed=i) for i in range(0, int(sys.argv[3]), 3)]  # a cell of rand_like.py (noise seed 0 of each form) instead of the subset
    done = {(r["method"], r["suite"], r["seed"]) for r in map(json.loads, open("results/rand_base.jsonl"))}  # rows already there are not rerun
    for r in shard([r for r in S if (sys.argv[1] + TAG, r["suite"], r["seed"]) not in done]):
        D = like(r["suite"], r["seed"]) if len(sys.argv) > 2 else (BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"]); assert D["truth"] == r.get("truth", D["truth"]); t = time.time(); E = globals()[sys.argv[1]](D["X"], D["y"], r["seed"]); secs = time.time() - t; Q = [score(e, D) for e in E]
        ok = [q[0] and q[2] <= nroots(D) for q in Q]; emit(dict(D["meta"], suite=r["suite"], method=sys.argv[1] + TAG, budget=BUDGET, secs=round(secs, 1), strict=ok[0], front_strict=any(ok), numeric=bool(Q[0][1] is not None and Q[0][1] < .01), maxerr=Q[0][1], n_terms=Q[0][2], expr=str(E[0])[:400], truth=D["truth"]))
