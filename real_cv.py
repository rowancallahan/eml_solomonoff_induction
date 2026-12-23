"""Cross-validated comparison on the 28 real DEVELOPMENT sets. usage: python real_cv.py fetch | run "METHODS" "SETS" (names, or k/n = the k-th of n hosts) -> results/real_cv/HOST.jsonl (env HOST, resumable, 4 processes)
Rows: the first 1500 of run_real.py. Splits: f0..f4 = five folds; e0..e2 = train on the lower ~70% of one of the 3 inputs most correlated with y, test above it. Every method sees the same rows.
Timed methods (ours, operon, pysr): 120 reference seconds = 120 F raw, F = median wall of 4 parallel `rand_like.py fair_term 109` / 20.3 s in WT/v2, before and after; ours gets .92 of it. env TIMES: multiple of the budget; env CAP: wall limit in raw seconds for the untimed ones (TabPFN). Predictions are stored (test, and training for ours), so every error measure and diagnosis is recomputed from them."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ |= dict(JULIA_PKG_SERVER="", JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1", TABPFN_DISABLE_TELEMETRY="1")
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
SPLITS, TIMED = [f"f{k}" for k in range(5)] + [f"e{k}" for k in range(3)], ("ours", "operon", "pysr")
NAMES = ("ctr23_grid_stability ctr23_abalone ctr23_white_wine ctr23_QSAR_fish_toxicity ctr23_naval_propulsion_plant ctr23_kin8nm pmlb_631_fri_c1_500_5 ctr23_red_wine pmlb_1028_SWD ctr23_space_ga pmlb_1030_ERA ctr23_airfoil_self_noise "
         "ctr23_concrete_compressive_strength ctr23_pumadyn32nh uci_yacht ctr23_cpu_activity ctr23_california_housing pmlb_574_house_16H ctr23_forest_fires uci_auto_mpg pmlb_1027_ESL pmlb_547_no2 pmlb_225_puma8NH ctr23_energy_efficiency "
         "ctr23_physiochemical_protein pmlb_609_fri_c0_1000_5 pmlb_215_2dplanes pmlb_1201_BNG_breastTumor").split(); assert len(NAMES) == 28
def data(n):
    import data_papers as D; X, y = D.load(n)[:2]; i = np.random.default_rng(0).permutation(len(y))[:1500]; X, y = np.asarray(X, float)[i], np.asarray(y, float)[i]; return X[:, X.std(0) > 0], y
def split(n, s):
    X, y = data(n); N, k = len(y), int(s[1:])
    if s[0] == "f": g = np.random.default_rng(1).permutation(N) % 5; tr = g != k
    else:
        c = np.abs([np.corrcoef(x, y)[0, 1] for x in X.T]); x = X[:, np.argsort(-c, kind="stable")[k]]; v = np.unique(x); q = np.array([(x <= u).mean() for u in v]); tr = x <= v[np.argmin(np.where(q < 1, abs(q - .7), 9))]
    use = X[tr].std(0) > 0; assert tr.sum() >= 100 and (~tr).sum() >= 10, (n, s, tr.sum()); return X[tr][:, use], y[tr], X[~tr][:, use], y[~tr]
def lin(m): from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; return make_pipeline(StandardScaler(), m)
def lasso(X, y, B): from sklearn.linear_model import LassoCV; m = lin(LassoCV(cv=5, random_state=0)).fit(X, y); return {"lasso": (m.predict, dict(size=int((m[-1].coef_ != 0).sum())))}
def ridge(X, y, B): from sklearn.linear_model import RidgeCV; return {"ridge": (lin(RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X, y).predict, {})}
def gbm(X, y, B): from sklearn.ensemble import HistGradientBoostingRegressor as H; return {"gbm": (H(random_state=0).fit(X, y).predict, {})}
def linear(X, y, B): import infer as I, bench_unified as U; m, _ = I.fast(X, y, budget=B, linear_only=True); st = max(m.cache.values(), key=lambda s: s.lp); return {"linear": (lambda Z: U.pred(st, Z), dict(size=len(st.trees)))}  # our own sparse linear posterior (spike and slab), highest-posterior model
def tabpfn(X, y, B):
    import torch; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; torch.set_num_threads(1)
    return {"tabpfn": (TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True, random_state=0).fit(X, y).predict, {})}
def ours(X, y, B):
    import bench_unified as U, graph_eml as G; g, d = U.fit(X, y, "normal", budget=.92 * B); st = d["st"]; m = d["m"]
    return {"ours": (lambda Z: U.pred(st, Z), dict(key=U.key(st), v=st.v.tolist(), noise=d["noise"], lp=float(st.lp), other=[U.key(g["st"]), float(g["logZ"]), float(d["logZ"])], K=len(st.trees), size=sum(len(G.nodes(e)) for e in st.trees) + len(st.trees) + st.top, sweeps=d["sweeps"], expanded=bool(d["expanded"]), n_scored=d["n_scored"], fit=U.pred(st, X).tolist()))}
def operon(X, y, B):
    from pyoperon.sklearn import SymbolicRegressor; import operon_pick
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=int(B), n_threads=1, random_state=0, model_selection_criterion="bayesian_information_criterion").fit(X, y)
    F = o.pareto_front_; S = lambda m: o.get_model_string(m["tree"], 17); k = operon_pick.pick(X, y, F); b = [S(m) for m in F].index(S(dict(tree=o.model_)))
    return {n: ((lambda Z, i=i: np.asarray(o.evaluate_model(F[i]["tree"], Z), float)), dict(eq=S(F[i]), size=F[i]["length"])) for n, i in (("operon_length", k["length"]), ("operon_bic", b), ("operon_mdl", k["mdl"]))}
def pysr(X, y, B):
    from pysr import PySRRegressor; import pysr_pick
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=B, parallelism="serial", deterministic=True, random_state=0, verbosity=0, progress=False, temp_equation_file=True, input_stream="devnull")
    m.fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])]); E = m.equations_; i = pysr_pick.pick(X, y, [dict(equation=r.equation, complexity=r.complexity, loss=r.loss) for r in E.itertuples()])
    return {n: ((lambda Z, i=i: np.asarray(m.predict(Z, index=i), float)), dict(eq=E.equation.iloc[i], size=int(E.complexity.iloc[i]))) for n, i in (("pysr", int(E.index.get_loc(m.get_best().name))), ("pysr_pick", i))}
def one(n, s, m, B):
    np.seterr(all="ignore"); X, y, Z, z = split(n, s); t = time.time(); A = globals()[m](X, y, B); fit = time.time() - t; P = {k: np.broadcast_to(np.asarray(f(Z), float), len(z)).tolist() for k, (f, _) in A.items()}
    print("ROW " + json.dumps(dict(secs_raw=round(time.time() - t if m == "tabpfn" else fit, 1), n=len(y), p=X.shape[1], out={k: dict(q, pred=P[k]) for k, (_, q) in A.items()}), default=lambda o: o.item()), flush=True)
def go(a):
    n, s, m, F = a; B = 120 * F * float(os.environ.get('TIMES', 1)); lim = "ulimit -v 9000000; " if m == "ours" else ""; t = time.time(); p = subprocess.run(["bash", "-c", f'{lim}exec timeout -k 10 {int(os.environ.get("CAP", 1.5 * B + 300))} "$@"', "_", sys.executable, __file__, "one", n, s, m, str(B)], capture_output=True, text=True)
    r = json.loads([l for l in p.stdout.splitlines() if l[:4] == "ROW "][-1][4:]) if p.returncode == 0 else dict(secs_raw=round(time.time() - t, 1), err=p.stderr[-500:]); return dict(dataset=n, split=s, method=m, host_factor=round(F, 3), status="ok" if p.returncode == 0 else f"exit {p.returncode}") | r
def cal(P):  # needs the worktree WT/v2 of commit b3ada31
    def run(_): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=f"{os.environ['WT']}/v2", capture_output=True, check=True); return (time.time() - t) / 20.3
    return float(np.median(P.map(run, range(4), chunksize=1)))
def fetch():
    import data_papers as D, urllib.request as W; H = json.load(open(f"{D.D}/manifest.json"))["files"]
    for n in NAMES:
        f = f"openml/{D.CTR[D.CTR.name == n[6:]].iloc[0].data_id}.arff" if n[:3] == "ctr" else f"uci/{n[4:]}.zip" if n[:3] == "uci" else f"pmlb/{n[5:]}/{n[5:]}.tsv.gz"; p = f"{D.D}/{f}"
        if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); W.urlretrieve(D.URL[f], p)
        assert D.sha(p) == H[f], f
    for n in NAMES: print(n, *data(n)[0].shape, [len(split(n, s)[1]) for s in SPLITS])
def run(M, S):
    k = [int(v) for v in S.split("/")] if "/" in S else None; N = NAMES[k[0]::k[1]] if k else S.split() ; assert set(N) <= set(NAMES); f = f"results/real_cv/{os.environ['HOST']}.jsonl"; os.makedirs("results/real_cv", exist_ok=True)
    done = {(r["dataset"], r["split"], r["method"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set(); J = [(n, s, m) for s in SPLITS for n in N for m in M.split() if (n, s, m) not in done]; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    with ThreadPool(4) as P, open(f, "a") as o:
        F = cal(P); print("host factor", round(F, 3), len(J), "fits", flush=True)
        for r in P.imap_unordered(go, [(*j, F) for j in J]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["dataset"], r["split"], r["method"], r["secs_raw"], r["status"], r.get("err", "")[-200:], flush=True)
        print("host factor after", round(cal(P), 3), flush=True)
if __name__ == "__main__": one(*sys.argv[2:5], float(sys.argv[5])) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
