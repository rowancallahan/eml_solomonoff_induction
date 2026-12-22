"""Real-data grid (28 DEVELOPMENT sets, splits of run_real.py). usage: python real_grid.py run METHOD[@BUDGET] ..   (4 processes, resumable) -> results/real_runs.jsonl, one row per fit with equation and front
       python real_grid.py rows -> results/grid_mae_real.jsonl, one row per dataset, method, budget (600 / 120), split      python real_grid.py table
Budget in reference-host seconds: raw = budget * factor, factor = median time of four fair_term runs over their reference times (grid_v2.REF), measured at each start. Memory cap 12 GB. Score = MAE on the measured y / MAE of median(y_train); a failed fit scores 1.
Untimed methods (v2, linear, trees, TabPFN) run once, up to 600 s; their 120 s row is the same fit if it took <= 120 s, else a failure. PySR, BMS, Operon and v2new use their whole budget, one fit per budget.
Operon: headline pick operon_pick (MDL at the estimated noise sd), side columns operon_bic, operon_length. eq_err = largest |stored equation - model prediction| on the test rows / MAE of the median."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ |= dict(JULIA_PKG_SERVER="", JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1", TABPFN_DISABLE_TELEMETRY="1")
import sys, re, json, time, subprocess, collections, numpy as np
from multiprocessing.pool import ThreadPool
RUNS, OUT, ANY = os.environ.get("RUNS", "results/real_runs.jsonl"), "results/grid_mae_real.jsonl", ("pysr", "bms", "operon", "v2new", "combined", "final1", "final1_ic"); names = lambda: __import__("real_mae").names()
NS = lambda: __import__("grid_mae").NS | dict(pow2=np.square, pow3=lambda a: a ** 3, fac=lambda a: __import__("scipy.special").special.gamma(a + 1), square=np.square)
def value(eq, X): return np.broadcast_to(np.asarray(eval(eq, NS() | {f"x{j + 1}": z for j, z in enumerate(X.T)}), float), len(X))
def lineq(a, c): return " + ".join([repr(float(a))] + [f"{float(v)!r}*x{j + 1}" for j, v in enumerate(c) if v != 0])
def linear(a, c): return (lambda Z: a + Z @ c), int((c != 0).sum()) + 1, lineq(a, c), {}
# adapters: (X, y, budget in raw seconds) -> predict, size, equation in x1.., extra fields
def sk(est):
    def f(X, y, B): mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 0, sd, 1); m = est().fit((X - mu) / sd, y); return linear(float(m.intercept_ - (m.coef_ / sd) @ mu), m.coef_ / sd)
    return f
def ridge(*a): from sklearn.linear_model import RidgeCV; return sk(lambda: RidgeCV(alphas=np.logspace(-3, 3, 13)))(*a)
def lasso(*a): from sklearn.linear_model import LassoCV; return sk(lambda: LassoCV(cv=5, random_state=0))(*a)
def rpkg(m):
    def f(X, y, B): import bl_ref; S, b = bl_ref.fit(m, X, y); c = np.zeros(X.shape[1]); c[S] = b; return linear(float(np.mean(y - X @ c)), c)
    return f
boom, susier = rpkg("boom"), rpkg("susier")
def ss(X, y, B): import baselines_fm as F; c = F.spike_slab(X, y, 0)[0]; return linear(float(np.mean(y - X @ c)), c)
def gbm(X, y, B): import run_real as R; return *R.gbm(X, y)[:2], "", {}
def tabpfn(X, y, B):
    import torch; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; torch.set_num_threads(1); return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True, random_state=0).fit(X, y).predict, None, "", {}
def graph(st, U, G):  # equation, size and prediction of a fitted graph
    import types, bench_suites as BS, sympy as sp; BS.sp = types.SimpleNamespace(**vars(sp) | dict(Float=lambda v, _: sp.Float(v, 17))); K = len(st.trees); it = iter([sp.Float(t, 17) for t in st.v[1 + K:]]); p = max([int(m) + 1 for t in st.trees for m in re.findall(r"\('x', (\d+)\)", repr(t))], default=1); xs = sp.symbols(f"x1:{p + 1}", real=True)
    e = sp.Float(st.v[0], 17) + sum(sp.Float(b, 17) * BS.sym(t, xs, it) for b, t in zip(st.v[1:1 + K], st.trees)); return (lambda Z: U.pred(st, Z)), sum(len(G.nodes(t)) for t in st.trees) + K + st.top, str(sp.exp(e) if st.top else e), dict(key=U.key(st), K=K, lp=float(st.lp))
def v2(X, y, B, **k): import bench_unified as U, graph_eml as G; g, r = U.fit(X, y, "normal", **k); f, n, e, d = graph(r["st"], U, G); return f, n, e, d | dict(rule_noise=r["noise"])
def final1(X, y, B, m="final1"): import grid_mae as GM; return combined(X, y, B, next(r for r in GM.final1() if (r["suite"], r["case"], r["method"]) == ("real", os.environ["DATASET"], m)))
def final1_ic(X, y, B): return final1(X, y, B, "final1_ic")
def combined(X, y, B, r=None):  # no fit: the stored row of the combined version (branch search-additive), its structure and constants
    import bench_unified as U, graph_eml as G, rand_diag as RD; r = r or [r for r in map(json.loads, subprocess.run(["git", "show", "origin/search-additive:results/grid_combined_real.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()) if r["case"] == os.environ["DATASET"]][0]
    assert r["status"] == "ok" and r["budget"] == int(B) == 120; m = G.Model(X, y, r["rule_noise"]); m.Pf = X[:48]; top, T = RD.parse(r["key"]); st = m.state(top, [(t, None) for t in T]); assert U.key(st) == r["key"] and len(st.v) == len(r["constants"]); st.v = np.array(r["constants"]); f, n, e, d = graph(st, U, G)
    return f, n, e, d | dict(rule_noise=r["rule_noise"], secs=r["secs"], secs_fit=r["secs_raw"], host_factor=r["host_factor"], code=r["code"], own=[r["mae_in"], r["mae_ex"], r["mse_in"], r["mse_ex"]])
def v2new(X, y, B): import graph_eml as G; assert G.__file__.startswith(os.environ["SPEED_DIR"]); return v2(X, y, B, budget=.92 * B)  # margin as in tools_speed/real_any.py
def syms(X): import sympy as sp, baselines_fm as F; S = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if X.min() > 0 else {"real": True})); F.SYM = lambda p: S; return S
def sindy(X, y, B):  # polynomials to degree 3, sin, cos, exp, log, 1/x; threshold by BIC (bench_classic.run_sindy)
    import bench_classic as BC; BC.refit_sympy = lambda *a: False; L = BC.sindy_lib
    def lib(X): T, nm = L(X); k = np.abs(T).max(0) > 0; return T[:, k], [n for n, q in zip(nm, k) if q]  # exp of a large negative input is 0 everywhere: such a column cannot be normalized
    BC.sindy_lib = lib; e = re.sub(r"\bx(\d+)", lambda m: f"x{int(m[1]) + 1}", BC.run_sindy(X, y, None, None)["expr"]); return (lambda Z: value(e, Z)), nnodes(e), e, {}
def autofeat(X, y, B):  # feateng_steps 2, on timeout or memory 1, then 0 (go)
    import autofeat as A, functools, sympy as sp, baselines_fm as F; k = int(os.environ["AF_STEPS"]); A.AutoFeatRegressor = functools.partial(A.AutoFeatRegressor, feateng_steps=k); K = np.flatnonzero(np.ptp(X, axis=0) > 0); syms(X[:, K]); e, p = F.m_autofeat(X[:, K], y); e = re.sub(r"\bx(\d+)", lambda m: f"x{K[int(m[1]) - 1] + 1}", sp.sstr(e, full_prec=True)); return (lambda Z: p(Z[:, K])), nnodes(e), e, dict(steps=k)  # an input that is constant in training gives NaN features: left out
def sissopp(X, y, B):  # sisso_dims.py: rung 2, dimension 1..3 by 5-fold CV, one-standard-error rule. Cap on the main fit; CV timed apart (secs_cv)
    import tempfile; d = tempfile.mkdtemp(); np.save(d + "/X.npy", X); np.save(d + "/y.npy", y); T = []
    def w(mode, cap):
        t = time.time(); p = subprocess.run(["timeout", str(round(cap)), os.path.expanduser("~/miniconda/envs/sisso/bin/python"), "sisso_dims.py", d + "/X.npy", d + "/y.npy", mode], capture_output=True, text=True); T.append(time.time() - t)
        if p.returncode: print(p.stderr[-400:], file=sys.stderr); sys.exit(p.returncode)
        return json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    D = w("fit", B); M = np.nan_to_num(np.array(w("cv", 5 * B), float), nan=np.inf); m = M.mean(0); i = m.argmin(); k = int(np.argmax(m <= m[i] + M[:, i].std(ddof=1) / 5 ** .5)); e = D[k]["expr"].replace("ln(", "log("); return (lambda Z: value(e, Z)), nnodes(e), e, dict(dim=k + 1, dims=D, secs_fit=T[0], secs_cv=T[1])
def gplearn(X, y, B): import real_mae as M; f, n, s = M.gplearn(X, y); return f, n, "", dict(program=s)
def pysr(X, y, B):
    from pysr import PySRRegressor; m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=B, parallelism="serial", deterministic=True, random_state=0, verbosity=0, progress=False, temp_equation_file=True, input_stream="devnull")
    m.fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])]); b = m.get_best(); return m.predict, int(b["complexity"]), str(b["equation"]), dict(front=[dict(expr=str(r.equation), length=int(r.complexity), mse=float(r.loss)) for r in m.equations_.itertuples()])
def bms(X, y, B):  # prior file: smallest nv >= p, largest np <= 10 (none: smallest np)
    import pandas as pd; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; from bms import BMS, available_priors; p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; A = available_priors(d + "/Prior"); nv = min(a[0] for a in A if a[0] >= p); A = [a for a in A if a[0] == nv]; pr = max([a for a in A if a[1] <= 10] or [min(A, key=lambda a: a[1])], key=lambda a: a[1])
    b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=min(pr[1], 10), prior_par=pr[3], seed=0, quiet=True); b.sample(max_time=B, quiet=True); t = b.mdl_model; P = list(t.par_values.values())[0]
    return (lambda Z: np.asarray(t.predict(pd.DataFrame(Z, columns=c)), float)), int(t.size), re.sub(r"_a\d+_", lambda m: f"({float(P[m[0]])!r})", t.pr(show_pow=True)), {}
def operon(X, y, B):
    from pyoperon.sklearn import SymbolicRegressor; import operon_pick
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=int(B), n_threads=1, random_state=0, model_selection_criterion="bayesian_information_criterion").fit(X, y)
    F = o.pareto_front_; S = lambda m: o.get_model_string(m["tree"], 17); eq = lambda m: S(m).replace("^", "**").replace("X", "x"); k = operon_pick.pick(X, y, F); b = [S(m) for m in F].index(S(dict(tree=o.model_))); f = lambda m: lambda Z: np.asarray(o.evaluate_model(m["tree"], Z), float)
    alt = {n: (f(F[i]), F[i]["length"], eq(F[i])) for n, i in (("operon_bic", b), ("operon_length", k["length"]))}; return f(F[k["mdl"]]), F[k["mdl"]]["length"], eq(F[k["mdl"]]), dict(sd=k["sd"], front=[dict(expr=S(m), length=m["length"], mse=float(m["mean_squared_error"]), mdl=v) for m, v in zip(F, k["mdls"])], alt=alt)
def one(name, m, B):
    if m == "v2new": sys.path.insert(0, os.environ["SPEED_DIR"])  # before any other import of graph_eml
    os.environ["DATASET"] = name; import run_real as R, data_papers as D; np.seterr(all="ignore"); X, y, j, tr, te, ex = R.split(*D.load(name)[:2]); t = time.time(); f, size, eq, extra = globals()[m](X[tr], y[tr], float(B)); secs = time.time() - t; alt = extra.pop("alt", {})
    def score(f, size, eq):
        out = dict(size=size, equation=eq)
        for c, i in (("in", te), ("ex", ex)):
            q = np.broadcast_to(np.asarray(f(X[i]), float), len(i)); base = np.abs(y[i] - np.median(y[tr])).mean(); assert base > 0; ok = bool(np.isfinite(q).all()); e = np.abs(value(eq, X[i]) - q) if eq else np.zeros(1); mae = np.abs(q - y[i]).mean()
            out[c] = dict(ok=ok, mae=float(mae) if ok else None, mae_median=float(base), score=float(mae / base) if ok else 1., r2=R.r2(y[i], q) if ok else None, eq_err=float(e.max() / base) if ok else None)
        return out
    main_, side = score(f, size, eq), {k: score(*v) for k, v in alt.items()}; total = time.time() - t  # TabPFN does its work in predict: its time is fit + predict
    print("\n" + json.dumps(dict(rss_mb=__import__("resource").getrusage(0).ru_maxrss // 1024, secs_raw=round(total if m == "tabpfn" else extra.get("secs_fit", secs), 1), secs_total=round(total, 1), p=X.shape[1], main=int(j), n_train=len(tr), n_in=len(te), n_ex=len(ex), **main_, **extra, alt=side), default=float))
PY = lambda m: os.environ["VENV"] + "/bin/python" if m in ("sindy", "autofeat") else sys.executable  # pysindy, autofeat: own environment
def go(a):
    for k in "210" if a[1] == "autofeat" else "0":
        r = go1(a, k)
        if r["status"] not in ("timeout", "oom"): break
    return r
def go1(a, k):
    n, m, b, F = a; B = round(b * F); t = time.time(); lim = "" if m in ("pysr", "tabpfn") else "ulimit -v 12000000; "; p = subprocess.run(["bash", "-c", f'{lim}exec timeout {6 * B + 60 if m == "sissopp" else B + (300 if m in ANY else 30)} "$@"', "_", PY(m), "real_grid.py", "one", n, m, str(B)], capture_output=True, text=True, env=os.environ | dict(AF_STEPS=k))
    r = dict(status="ok") | json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else dict(secs_raw=round(time.time() - t, 1), status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr or p.returncode in (-9, 137) else "crash", err=p.stderr[-400:]); return dict(dataset=n, method=m, budget=b, host_factor=round(F, 3), secs=round(r["secs_raw"] / F, 1)) | r
def WIDE(): import data_papers as D; return {n for n in names() if D.load(n)[0].shape[1] >= 9}  # v2new may use 8 GB per fit: SETS=wide NPROC=2, SETS=narrow NPROC=4; SETS may also list data sets
def cal(i): import grid_v2 as V; t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", str(i)], capture_output=True, check=True); return (time.time() - t) / V.REF[i]
def run(*M):
    import grid_v2 as V; done = {(r["dataset"], r["method"], r["budget"]) for r in map(json.loads, open(RUNS))} if os.path.exists(RUNS) else set(); S = os.environ.get("SETS"); jobs = [(n, *(s.split("@") + ["600"])[:2]) for s in M for n in names() if not S or n in S.split(",") or S == ("wide" if n in WIDE() else "narrow")]
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(RUNS, "a") as f:
        fs = [float(os.environ["FACTOR"])] if "FACTOR" in os.environ else P.map(cal, V.REF, chunksize=1); F = float(np.median(fs)); print("host factor", round(F, 3), np.round(fs, 2), flush=True)
        for r in P.imap_unordered(go, [(n, m, int(b), F) for n, m, b in jobs if (n, m, int(b)) not in done]): f.write(json.dumps(r) + "\n"); f.flush(); print(r["dataset"], r["method"], r["budget"], r["secs"], r["status"], r.get("err", "")[-200:], flush=True)
def second(r, X, y, tr, te, ex):  # pysr_pick.py (grid-audit) on the stored front of a PySR fit
    import pysr_pick as PP, run_real as RR; np.seterr(all="ignore"); F = [dict(expr=m["expr"], loss=m["mse"], complexity=m["length"]) for m in r["front"]]; m = F[PP.pick(X[tr], y[tr], F)]; o = dict(size=m["complexity"], equation=m["expr"])
    for c, i in (("in", te), ("ex", ex)): q = value(m["expr"], X[i]); ok = bool(np.isfinite(q).all()); mae = np.abs(q - y[i]).mean(); base = r[c]["mae_median"]; o[c] = dict(ok=ok, mae=float(mae) if ok else None, mae_median=base, score=float(mae / base) if ok else 1., r2=RR.r2(y[i], q) if ok else None, eq_err=0.)
    return o
def default(r, X, y, tr, te, ex):  # Operon's own pick on the stored front: MDL at noise sd 1, recomputed (the stored mdl is the one at the estimated sd)
    import operon_pick as OP, pyoperon as op; np.seterr(all="ignore"); ds, P, names_ = OP.problem(X[tr], y[tr]); mse = lambda f: np.mean((f - y[tr]) ** 2)
    F = [m for m in r["front"] if abs(mse(np.asarray(op.Evaluate(op.DispatchTable(), OP.parse(m["expr"], names_), ds, P.TrainingRange), float)) - m["mse"]) < 1e-3 * m["mse"] + 1e-9 * y[tr].var()]; assert len(F) >= len(r["front"]) - 1  # one member (forest_fires, 8,000 nats behind) is not its printed equation
    m = F[OP.pick(X[tr], y[tr], F, 1.)["mdl"]]; assert abs(mse(value(m["expr"].replace("^", "**").replace("X", "x"), X[tr])) / m["mse"] - 1) < .01; return second(r | dict(front=[m | dict(expr=m["expr"].replace("^", "**").replace("X", "x"))]), X, y, tr, te, ex)
def rows():  # mse / mse of the median from the stored R2 and the split's own y
    import run_real as R, data_papers as DP; out, V, DAT = {}, {}, {}
    for n in names(): X, y, j, tr, te, ex = R.split(*DP.load(n)[:2]); DAT[n] = X, y, tr, te, ex; V[n] = {c: (np.var(y[i]), np.mean((y[i] - np.median(y[tr])) ** 2)) for c, i in (("in", te), ("ex", ex))}
    def put(r, m, b, s, status, src):
        for c in ("in", "ex"): q = s[c] if status == "ok" else dict(ok=False, mae=None, mae_median=None, score=1., r2=None, eq_err=None); out[r["dataset"], m, b, c] = dict(dataset=r["dataset"], method=m, budget=b, split=c, status=status if status != "ok" or q["ok"] else "nonfinite", mae=q["mae"], mae_median=q["mae_median"], score=q["score"], mse=None if q["r2"] is None else (1 - q["r2"]) * V[r["dataset"]][c][0], score_mse=1. if q["r2"] is None else (1 - q["r2"]) * V[r["dataset"]][c][0] / V[r["dataset"]][c][1], r2=q["r2"], size=s.get("size") if status == "ok" else None, secs=r["secs"], host_factor=r.get("host_factor"), n_train=r.get("n_train"), p=r.get("p"), equation=s.get("equation", "") if status == "ok" else "", eq_err=q["eq_err"], src=src, dev=True)
    for r in map(json.loads, open("results/real_mae.jsonl")):  # first runs: 120 raw seconds, no host correction; replaced below where the new runs exist
        s = {c: dict(ok=r.get("mae_" + c) is not None, mae=r.get("mae_" + c), mae_median=r.get("base_" + c), score=r[k], r2=r.get("r2_" + c), eq_err=None) for c, k in (("in", "in_"), ("ex", "ex"))} | dict(size=r.get("size"), equation=r.get("eq", "")); put(r, dict(operon="operon_bic_unscaled", pysr="pysr_unscaled", bms="bms_unscaled", gplearn="gplearn_unscaled").get(r["method"], r["method"]), 120, s, "timeout" if r["late"] else r["status"], "real_mae")
    for r in map(json.loads, open(RUNS)):  # stored rows of the combined version: its own errors must come out
        if "own" in r: assert r["status"] == "ok" and np.allclose([r["in"]["score"], r["ex"]["score"]], r["own"][:2], rtol=1e-5), (r["dataset"], r["own"], r["in"]["score"], r["ex"]["score"])
    for r in [r for f in FILES() for r in map(json.loads, open(f))]:  # the last two: fits of other sessions
        for b in ([r["budget"]] if r["method"] in ANY else [600, 120]):
            st = "timeout" if r["status"] == "ok" and r["method"] not in ANY and r["secs"] > b else r["status"]; put(r, r["method"], b, r, st, "real_runs"); [put(r, k, b, s, st, "real_runs") for k, s in r.get("alt", {}).items()]
            if r["method"] == "pysr" and r["status"] == "ok": put(r, "pysr_pick", b, second(r, *DAT[r["dataset"]]), "ok", "real_runs")
            if r["method"] == "operon": put(r, "operon_default", b, default(r, *DAT[r["dataset"]]) if st == "ok" else {}, st, "real_runs")
            if r["method"] == "operon" and r["status"] != "ok": [put(r, k, b, {}, st, "real_runs") for k in ("operon_bic", "operon_length")]
    for k in [k for k in out if k[1].endswith("_unscaled") and (k[0], k[1][:-9], *k[2:]) in out]: del out[k]  # a rerun at 120 reference seconds replaces the old row
    open(OUT, "w").write("".join(json.dumps(r) + "\n" for r in out.values())); print(len(out), "rows", sorted(collections.Counter((k[1], k[2]) for k in out).items()))
def table():
    D = collections.defaultdict(dict); N = names()
    for r in map(json.loads, open(OUT)): D[r["method"], r["budget"], r["split"]][r["dataset"]] = r
    for b in (600, 120):
        ms = sorted({m for m, q, _ in D if q == b}, key=lambda m: np.mean([min(1, r["score"]) for r in D[m, b, "in"].values()])); print(f"\n### {b} s (development data)\n\n| method | sets | in-range: average | median | extrapolation: average | median | squared error: in-range average | extrapolation average | failed | v2 better / worse in-range | extrapolation |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for m in ms:
            A, E = D[m, b, "in"], D[m, b, "ex"]; s = lambda Q: np.array([r["score"] for r in Q.values()]); vs = lambda c: "" if m == "v2" or ("v2", b, c) not in D else "{} / {}".format(*[sum(g * (D["v2", b, c][n]["score"] - r["score"]) > .02 for n, r in D[m, b, c].items() if n in D["v2", b, c]) for g in (-1, 1)]); print(f"| {m} | {len(A)} | {np.minimum(s(A), 1).mean():.3f} | {np.median(s(A)):.3f} | {np.minimum(s(E), 1).mean():.3f} | {np.median(s(E)):.3f} | {np.mean([min(1, r['score_mse']) for r in A.values()]):.3f} | {np.mean([min(1, r['score_mse']) for r in E.values()]):.3f} | {sum(r['status'] not in ('ok', 'nonfinite') for r in A.values())} | {vs('in')} | {vs('ex')} |")
        for c in ("in", "ex"): print(f"\n{'In-range' if c == 'in' else 'Extrapolation'}, score per dataset ({b} s)\n\n| dataset | " + " | ".join(ms) + " |\n|---|" + "---|" * len(ms)); [print(f"| {n} | " + " | ".join("" if n not in D[m, b, c] else f"{D[m, b, c][n]['score']:.3g}" + ("" if D[m, b, c][n]["status"] == "ok" else " " + D[m, b, c][n]["status"]) for m in ms) + " |") for n in N]
def paired(a="v2", B=4000):  # v2 minus method on the sets both have (scores capped at 1), 90% interval resampling data sets
    D = {(r["method"], r["budget"], r["split"], r["dataset"]): r for r in map(json.loads, open(OUT))}; rng = np.random.default_rng(0); print(f"\n### {a} minus method, same data sets, capped mean, 90% interval (negative: {a} better)\n\n| budget | method | sets | in-range MAE | extrapolation MAE | in-range MSE | extrapolation MSE |\n|---|---|---|---|---|---|---|")
    for b in (600, 120):
        for m in sorted({k[0] for k in D if k[1] == b} - {a}):
            N = [n for n in names() if (m, b, "in", n) in D and (a, b, "in", n) in D]; I = rng.integers(max(len(N), 1), size=(B, len(N))); C = []
            if not N: continue
            for f in ("score", "score_mse"):
                for c in ("in", "ex"): d = np.array([min(1, D[a, b, c, n][f]) - min(1, D[m, b, c, n][f]) for n in N]); lo, hi = np.quantile(d[I].mean(1), (.05, .95)); C.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"| {b} | {m} | {len(N)} | " + " | ".join(C) + " |")
EXT = {"grid-v2-wide": "real_operon600", "grid-linear": "real_pysr600 real_bms600", "grid-pysr-b": "real_pysr120", "bl-grid": "real_bms120"}  # real_bms120 is made from grid_bms_real120 (format of real_mae.py) by bms120()  # fits run by other sessions with this script, read from their branches
def pull():
    subprocess.run(["git", "fetch", "-q", "origin"], check=True)
    for b, F in EXT.items():
        have = subprocess.run(["git", "ls-tree", "--name-only", f"origin/{b}", "results/"], capture_output=True, text=True, check=True).stdout.split()
        for f in [f"results/{f}.jsonl" for f in F.split()]:
            if f in have: open(f, "w").write(subprocess.run(["git", "show", f"origin/{b}:{f}"], capture_output=True, text=True, check=True).stdout)
def bms120():  # BMS at 120 reference seconds, run with real_mae.bms (same loader, split, settings): parameters put in, each equation must give the stored errors
    import run_real as R, data_papers as DP; np.seterr(all="ignore"); out = []
    for r in map(json.loads, subprocess.run(["git", "show", "origin/bl-grid:results/grid_bms_real120.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()):
        t, P = r["eq"].split(" | "); P = list(json.loads(P).values())[0]; e = re.sub(r"_a\d+_", lambda m: f"({P[m[0]]})", t); X, y, j, tr, te, ex = R.split(*DP.load(r["dataset"])[:2]); assert r["status"] == "ok" and r["host_factor"] == 1.491; o = dict(dataset=r["dataset"], method="bms", budget=120, host_factor=1.491, secs=r["secs_ref"], secs_raw=r["secs"], status="ok", p=r["p"], n_train=r["n_train"], size=r["size"], equation=e)
        for c, i, k in (("in", te, "in_"), ("ex", ex, "ex")):
            v = value(e, X[i]); mae = np.abs(v - y[i]).mean(); ok = bool(np.isfinite(v).all()); assert abs(mae - r["mae_" + c]) < 1e-6 * r["base_" + c] if ok else r[k] >= 1, (r["dataset"], c, mae, r["mae_" + c]); o[c] = dict(ok=ok, mae=r["mae_" + c], mae_median=r["base_" + c], score=r[k], r2=r["r2_" + c], eq_err=float(abs(mae - r["mae_" + c]) / r["base_" + c]) if ok else None)
        out.append(o)
    assert len(out) == 28; open("results/real_bms120.jsonl", "w").write("".join(json.dumps(o) + "\n" for o in out))
FILES = lambda: [RUNS] + [f"results/{f}.jsonl" for F in EXT.values() for f in F.split() if os.path.exists(f"results/{f}.jsonl")]
def nnodes(e):  # nodes of a printed equation: operators, functions, variables, constants (a weighted input = 3 nodes)
    import ast; T = list(ast.walk(ast.parse(e.strip(), mode="eval"))); return sum(isinstance(t, (ast.BinOp, ast.Call, ast.Constant)) for t in T) + sum(isinstance(t, ast.Name) for t in T) - sum(isinstance(t, ast.Call) for t in T) + sum(isinstance(t, ast.UnaryOp) and not isinstance(t.operand, ast.Constant) for t in T)
def short(cap=20):  # per set: lowest in-range test score of ANY stored formula with <= cap nodes, every method and every member of the PySR / Operon fronts. Chosen on the test rows: an existence check, not a method
    import run_real as R, data_papers as DP; F = collections.defaultdict(list)
    for r in map(json.loads, open(OUT)):
        if r["equation"] and r["src"] == "real_runs": F[r["dataset"]].append((r["method"], r["equation"]))
    for f in FILES():
        for r in map(json.loads, open(f)): F[r["dataset"]] += [(r["method"] + " front", m["expr"].replace("^", "**").replace("X", "x")) for m in r.get("front", [])]
    out = {}
    for n in names():
        X, y, j, tr, te, ex = R.split(*DP.load(n)[:2]); base = np.abs(y[te] - np.median(y[tr])).mean(); Q = [(np.abs(value(e, X[te]) - y[te]).mean() / base, nnodes(e), m) for m, e in set(F[n]) if nnodes(e) <= cap]; out[n] = min((q for q in Q if np.isfinite(q[0])), default=(np.inf, 0, "none"))
    return out
def causes(a="v2"):
    """Why v2 trails the best method, one line per set, in-range score at 600 s (PySR, BMS, Operon: 600 s if there, else 120 s). d = .02 is a tie. Rules, first match:
    timeout: the fit failed | level: within d of the best | linear part collapsed: a linear method is better by > d and v2 uses fewer inputs than boom selects | missed structure: another equation is better by > d
    | no short equation: no equation is better by > d, only TabPFN or gradient boosting"""
    D = {}; [D.setdefault((r["dataset"], r["method"].replace("_unscaled", "")), r) for r in sorted((r for r in map(json.loads, open(OUT)) if r["split"] == "in"), key=lambda r: -r["budget"])]; d = .02; LIN, EQ, BB = ("ridge", "lasso", "boom", "susier"), ("pysr", "pysr_pick", "bms", "operon", "operon_bic", "sindy", "autofeat", "sissopp"), ("tabpfn", "gbm"); C = collections.Counter()
    used = lambda r: len(set(re.findall(r"x\d+", r["equation"]))); print(f"\n### Why {a} trails, per data set (in-range, 600 s; rules in `real_grid.py causes`)\n\n| dataset | {a} | best | best equation | inputs: {a} / boom / all | cause | any formula <= 20 nodes | within 5% of TabPFN | <= 40 nodes | within 5% |\n|---|---|---|---|---|---|---|---|---|---|")
    B, B2 = short(), short(40); near = lambda q, n: 'yes' if q[n][0] <= 1.05 * D[n, 'tabpfn']['score'] else 'no'
    for n in names():
        S = {m: min(1., D[n, m]["score"]) for m in (a, *LIN, *EQ, *BB) if (n, m) in D}; v = S.pop(a, None)
        if v is None: continue
        b = min(S, key=S.get); e = min((m for m in S if m not in BB), key=S.get); l = min(LIN, key=S.get); r = D[n, a]; u, k = used(r), used(D[n, "boom"])
        c = "timeout" if r["status"] not in ("ok", "nonfinite") else "level" if v <= S[b] + d else "linear part collapsed" if S[l] < v - d and u < k else f"missed structure ({e})" if S[e] < v - d else "no short equation"
        C[c.split(" (")[0]] += 1; print(f"| {n} | {v:.3f} | {b} {S[b]:.3f} | {e} {S[e]:.3f} | {u} / {k} / {D[n, 'boom']['p']} | {c} | {B[n][0]:.3f} ({B[n][2]}, {B[n][1]}) | {near(B, n)} | {B2[n][0]:.3f} ({B2[n][2]}, {B2[n][1]}) | {near(B2, n)} |")
    print("\nCounts:", ", ".join(f"{k} {v}" for k, v in C.most_common()))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
