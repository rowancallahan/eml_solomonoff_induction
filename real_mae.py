"""MAE on the 28 real datasets of run_real.py (DEVELOPMENT data), same splits, fits and settings. usage: python real_mae.py   (4 processes, resumable) -> results/real_mae.jsonl | python real_mae.py table
in_ / ex = MAE on the measured y / MAE of the training median, on the in-range test rows and on the upper 30% of the main input. 120 s per method (env BMS_DIR: clone of bitbucket.org/rguimera/machine-scientist).
v2 has no time budget: it runs up to CAP s and `late` marks fits over 120 s (failures at equal budget).  Crash, timeout, non-finite: score 1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ |= dict(BUDGET="120", JULIA_PKG_SERVER="", JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1")
import sys, json, time, subprocess, collections, urllib.request, numpy as np
from multiprocessing.pool import ThreadPool
CAP, M, OUT = 900, ("lasso", "gbm", "gplearn", "v2", "bms", "operon", "pysr"), "results/real_mae.jsonl"; OLD = "origin/paper-benchmarks:results/real_paper.jsonl"
def names(): return list(dict.fromkeys(json.loads(l)["dataset"] for l in subprocess.run(["git", "show", OLD], capture_output=True, text=True, check=True).stdout.splitlines()))
def fetch():
    import data_papers as D; H = json.load(open(f"{D.D}/manifest.json"))["files"]
    for n in names():
        f = f"openml/{D.CTR[D.CTR.name == n[6:]].iloc[0].data_id}.arff" if n.startswith("ctr23_") else f"uci/{n[4:]}.zip" if n.startswith("uci_") else f"pmlb/{n[5:]}/{n[5:]}.tsv.gz"; p = f"{D.D}/{f}"
        if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); urllib.request.urlretrieve(D.URL[f], p)
        assert D.sha(p) == H[f], f
def gplearn(X, y):  # settings of bench_classic.run_gplearn, its own predict
    from gplearn.genetic import SymbolicRegressor; from gplearn.functions import make_function
    m = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1)), random_state=0, n_jobs=1).fit(X, y); return m.predict, int(m._program.length_), str(m._program)
def bms(X, y):  # as rand_base.bms (prior file: smallest nv >= p, largest np <= 10), but p = 14..39 has files with more parameters only: then the smallest np; its own predict
    import pandas as pd; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; from bms import BMS, available_priors
    p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; A = available_priors(d + "/Prior"); nv = min(a[0] for a in A if a[0] >= p); A = [a for a in A if a[0] == nv]; pr = max([a for a in A if a[1] <= 10] or [min(A, key=lambda a: a[1])], key=lambda a: a[1])
    b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=min(pr[1], 10), prior_par=pr[3], seed=0, quiet=True); b.sample(max_time=120, quiet=True); t = b.mdl_model; return (lambda Z: np.asarray(t.predict(pd.DataFrame(Z, columns=c)), float)), int(t.size), str(t) + " | " + str(t.par_values)
def operon(X, y):  # as run_real.operon, but the final formula is picked by BIC (run_real: training MSE; pyoperon default: MDL with noise sd fixed at 1)
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=120, n_threads=1, random_state=0, model_selection_criterion="bayesian_information_criterion").fit(X, y)
    return o.predict, int(o.model_.Length), o.get_model_string(o.model_, 12)
def one(name, m):
    import run_real as R, data_papers as D; np.seterr(all="ignore"); X, y, j, tr, te, ex = R.split(*D.load(name)[:2]); f = dict(gplearn=gplearn, bms=bms, operon=operon)[m] if m in ("gplearn", "bms", "operon") else getattr(R, m)
    t = time.time(); pr, size, eq = f(X[tr], y[tr]); secs = time.time() - t; out = dict(p=X.shape[1], main=int(j), n_train=len(tr), n_in=len(te), n_ex=len(ex), secs=round(secs, 1), size=size, status="ok", eq=eq)
    for c, i in (("in_", te), ("ex", ex)):
        q = np.broadcast_to(np.asarray(pr(X[i]), float), len(i)); ok = np.isfinite(q).all(); mae = np.abs(q - y[i]).mean(); base = np.abs(y[i] - np.median(y[tr])).mean(); assert base > 0; out |= {c: float(mae / base) if ok else 1., "mae_" + c.strip("_"): float(mae) if ok else None, "base_" + c.strip("_"): float(base), "r2_" + c.strip("_"): R.r2(y[i], q) if ok else None}
    print(json.dumps(out))
def go(a):
    n, m = a; t = time.time(); lim = "ulimit -v 4500000; " if m == "v2" else ""; p = subprocess.run(["bash", "-c", f'{lim}exec timeout {CAP if m == "v2" else 420} "$@"', "_", sys.executable, "real_mae.py", "one", n, m], capture_output=True, text=True)
    r = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(secs=round(time.time() - t, 1), in_=1., ex=1., status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr else "crash", err=p.stderr[-300:]); return dict(dataset=n, method=m, budget=120, dev=True) | r | dict(late=m == "v2" and r["secs"] > 120)
def table():
    R = [json.loads(l) for l in open(OUT)]; D = {(r["dataset"], r["method"]): r for r in R}; N = names(); assert len(D) == len(R); V = {m: (m, 0) for m in M} | {"v2 at 120 s": ("v2", 1)}; g = lambda r, c, cut: 1. if cut and r["late"] else r[c]
    for c, t in (("in_", "In-range"), ("ex", "Extrapolation")):
        print(f"\n**{t}** (development data)\n\n| method | n | median | capped mean | < .01 | > 1 | failed | v2 better / worse |\n|---|---|---|---|---|---|---|---|")
        for l, (m, cut) in V.items():
            K = [n for n in N if (n, m) in D]; v = np.array([g(D[n, m], c, cut) for n in K]); w = np.array([D[n, "v2"][c] if (n, "v2") in D else np.nan for n in K]); t_ = .02; print(f"| {l} | {len(K)} | {np.median(v):.3f} | {np.minimum(v, 1).mean():.3f} | {(v < .01).sum()} | {(v > 1).sum()} | {sum(D[n, m]['status'] != 'ok' or cut and D[n, m]['late'] or D[n, m].get('mae_' + c.strip('_')) is None for n in K)} | {'' if m == 'v2' else f'{(w < v - t_).sum()} / {(w > v + t_).sum()}'} |")
        print(f"\n| dataset | " + " | ".join(M) + " |\n|---|" + "---|" * len(M)); [print(f"| {n} | " + " | ".join(f"{D[n, m][c]:.3g}" + ("" if D[n, m]["status"] == "ok" else " " + D[n, m]["status"]) + ("*" if D[n, m]["late"] else "") if (n, m) in D else "" for m in M) + " |") for n in N]
if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]: one(*sys.argv[2:]); sys.exit()
    if sys.argv[1:] == ["table"]: table(); sys.exit()
    fetch(); assert os.path.isdir(os.environ["BMS_DIR"]); done = {(r["dataset"], r["method"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    with ThreadPool(4) as P, open(OUT, "a") as f:
        for r in P.imap_unordered(go, [(n, m) for m in M for n in names() if (n, m) not in done]): f.write(json.dumps(r) + "\n"); f.flush()
