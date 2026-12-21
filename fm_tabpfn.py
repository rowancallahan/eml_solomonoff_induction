"""TabPFN v2 as a prediction baseline: in-distribution vs extrapolation (train lower 70% of each input range, test upper 30%).
usage: python fm_tabpfn.py classic|autofe|lin [SEEDS] >> results/fm_tabpfn_{classic,autofe,lin}.jsonl      python fm_tabpfn.py table|plot
classic: 40 equations, 5% noise, N=300 (bench_classic), refit of our macro formula (results/classic_macro.jsonl) on the same noisy train data.
autofe: bench_autofe truths, p=5, N=1000, SNR 10, box [.5,3] (gravity as in baselines_fm.run_tab).  lin: bench_linreg.REGIMES, in-distribution only
(x ~ N(0,1) has no box; extrapolation = train on x_1 < median-ish is not defined there), N=2000 full N, 5 regimes x seed 0 (N=2000,p=100 takes ~450 s per fit on CPU)."""
import os, sys, re, json, time, itertools, numpy as np
from baselines_fm import tabpfn, boxes
import bench_classic as BC, bench_autofe as B, bench_linreg as L
from scipy.optimize import least_squares
r2 = lambda pr, f: float(1 - np.mean((pr - f) ** 2) / np.var(f))
rmse = lambda pr, f: float(np.sqrt(np.mean((pr - f) ** 2)))
SC = dict(add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide, inv=lambda a: 1 / a, sq=np.square, cube=lambda a: a ** 3, sqrt=np.sqrt,
          ln=np.log, exp=np.exp, sin=np.sin, cos=np.cos)
def macro_fn(s):  # parse a macro_eml.formula string -> (g(X, params), params0); non-integer floats and c's are refit, integers stay fixed
    m = re.search(r"\s*\[c = (.*)\]$", s); cs = [float(v) for v in m.group(1).split(",")] if m else []; s = s[:m.start()] if m else s
    assert not re.search(r"\bi\b", s); p0 = []
    def num(mm):
        p0.append(float(mm.group())); return f"q[{len(p0) - 1}]"
    s = re.sub(r"(?<![\w.\[])\d+\.\d*(?:e[+-]?\d+)?(?![\w\]])|(?<![\w.\[])\d+e[+-]?\d+|(?<![\w.\[])\d+\.\d+", num, s)  # floats, not x1 / ints
    it = iter(cs); s = re.sub(r"\bc\b", lambda mm: num(re.match(".*", str(next(it)))), s)
    s = re.sub(r"x(\d+)", lambda mm: f"X[:,{int(mm.group(1)) - 1}]", s)
    return (lambda X, q: eval(s, dict(SC, X=X, q=q, exp=np.exp))), np.array(p0)
def refit_macro(s, X, y, tests):
    g, p0 = macro_fn(s)
    with np.errstate(all="ignore"):
        res = lambda q: np.nan_to_num(g(X, q) - y, nan=1e6, posinf=1e6, neginf=-1e6)
        q = least_squares(res, p0, method="lm", max_nfev=2000).x if len(p0) else p0
        return [np.broadcast_to(g(Z, q), (len(Z),)) for Z in tests]
def metrics(pr, f, tag):
    with np.errstate(all="ignore"): return {f"r2_{tag}": r2(pr, f) if np.isfinite(pr).all() else float("nan"), f"rmse_{tag}": rmse(pr, f), f"nrmse_{tag}": rmse(pr, f) / f.std()}
def emit(**r): print(json.dumps(r, default=float), flush=True)

def run_classic(seeds):
    ours = {(r["target"], r["noise"], r["seed"]): r["expr"] for r in map(json.loads, open("results/classic_macro.jsonl"))}
    for seed, (name, (_, fn, box)) in itertools.product(seeds, BC.T.items()):
        lo, hi = np.array(box, float).T; rng = np.random.default_rng(seed)
        X = boxes(lo, hi, 300, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(*X.T)
        y = f + .05 * np.sqrt(np.mean(f ** 2)) * rng.standard_normal(300); fi, fe = fn(*Xi.T), fn(*Xe.T)
        t = time.time(); m = tabpfn(X, y); pi, pe = m(Xi), m(Xe); secs = time.time() - t
        o = {}
        if (name, .05, seed) in ours:  # macro was fit on the full box; here its structure is refit on the train box only
            oi, oe = refit_macro(ours[name, .05, seed], X, y, [Xi, Xe]); o = {"ours": ours[name, .05, seed]} | metrics(oi, fi, "in_ours") | metrics(oe, fe, "ext_ours")
        emit(bench="classic", target=name, seed=seed, p=len(lo), secs=secs, **metrics(pi, fi, "in_tabpfn"), **metrics(pe, fe, "ext_tabpfn"), **o)

def run_autofe(seeds):
    for truth, seed in itertools.product(["linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "gravity"], seeds):
        *_, true = B.sim(truth, 5, 1000, 10, seed); rng = np.random.default_rng(seed); lo, hi = np.full(5, .5), np.full(5, 3.)
        if truth == "gravity": lo[:3], hi[:3] = 1, (5, 5, 3)
        fn = lambda X: (lambda e: np.exp(e) if true["link"] == "log" else e)(true["a"] + sum(v * g(X) for v, g in zip(true["coef"].values(), true["feats"])))
        X = boxes(lo, hi, 1000, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(X)
        y = f + f.std() / 10 * rng.standard_normal(len(f)); t = time.time(); m = tabpfn(X, y); pi, pe = m(Xi), m(Xe)
        import autofe as A; t2 = time.time(); mo = A.fit(X, y, "gaussian")["models"][0]  # our autofe pipeline, fit on the train box only
        emit(bench="autofe", target=truth, seed=seed, p=5, secs=time.time() - t, secs_ours=time.time() - t2, **metrics(pi, fn(Xi), "in_tabpfn"), **metrics(pe, fn(Xe), "ext_tabpfn"),
             **metrics(A.predict(mo, Xi), fn(Xi), "in_ours"), **metrics(A.predict(mo, Xe), fn(Xe), "ext_ours"))

REG = {k: L.REGIMES[k] for k in ("p100", "p100_int", "p500_n50", "p1000_n50_int")} | {"p250": dict(p=250)}  # owner-chosen 5 regimes, full N, seed 0
def run_lin(seeds):
    for (name, kw), seed in itertools.product([(n, REG[n]) for n in (os.environ.get("REGS") or ",".join(REG)).split(",")], seeds):
        X, y, Xt, yt, beta, gamma = L.sim(kw["p"], seed, **{k: v for k, v in kw.items() if k != "p"}); n = len(y)
        ft = yt - 0  # noisy test target; noise-free mean not returned, so R^2 is vs noisy yt (ceiling ~ SNR^2/(1+SNR^2) = 0.99)
        t = time.time(); m = tabpfn(X[:n], y[:n]); pr = m(Xt)
        ols = np.linalg.lstsq(np.c_[np.ones(n), X[:n]], y[:n], rcond=None)[0] if n > kw["p"] + 1 else None
        o = metrics(np.c_[np.ones(len(Xt)), Xt] @ ols, yt, "ols") if ols is not None else {}
        emit(bench="lin", target=name, seed=seed, p=kw["p"], n=n, secs=time.time() - t, **metrics(pr, yt, "in_tabpfn"), **{k.replace("in_ols", "ols"): v for k, v in o.items()})

def table():
    import pandas as pd
    out = []
    for b in sys.argv[2:] or ("classic", "autofe", "lin"):
        d = pd.DataFrame(map(json.loads, open(f"results/fm_tabpfn_{b}.jsonl"))); cols = [c for c in d if c.startswith(("r2_", "nrmse_"))]
        med = d[cols].median().round(3); n = len(d)
        out.append(f"{b} (n={n}): " + ", ".join(f"{c}={v}" for c, v in med.items()))
        if b != "lin":
            g = d.groupby("target")[cols].median().round(3); out.append(g.to_markdown())
            for m in ("ext", "in"):
                if f"nrmse_{m}_ours" in d: ok = d.dropna(subset=[f"nrmse_{m}_ours"]); out.append(f"{m}: TabPFN better than ours on {(ok[f'nrmse_{m}_tabpfn'] < ok[f'nrmse_{m}_ours']).mean():.0%} of {len(ok)} runs")
        else: out.append(d.groupby("target")[cols].median().round(3).to_markdown())
    print("\n".join(out))
def plot():
    import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = pd.DataFrame(map(json.loads, open("results/fm_tabpfn_classic.jsonl"))).dropna(subset=["nrmse_ext_ours"]); fig, ax = plt.subplots(figsize=(5, 5))
    ax.loglog(d.nrmse_ext_ours.clip(1e-6), d.nrmse_ext_tabpfn.clip(1e-6), "o", ms=4, c="#257de0"); ax.plot([1e-6, 10], [1e-6, 10], "k:")
    ax.set(xlabel="ours (refit on train box): extrapolation NRMSE", ylabel="TabPFN v2: extrapolation NRMSE", title="classic 40 eqs, N=300, 5% noise"); fig.tight_layout(); fig.savefig("figures/fm_tabpfn.png", dpi=150)

def job_macro(a):  # macro pipeline run on the train-box data only: structure AND constants selected there
    import macro_eml as M
    seed, name = a; _, fn, box = BC.T[name]; lo, hi = np.array(box, float).T; rng = np.random.default_rng(seed)
    X = boxes(lo, hi, 300, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(*X.T)
    y = f + .05 * np.sqrt(np.mean(f ** 2)) * rng.standard_normal(300); t = time.time(); d = M.posterior(X, y)[0]
    return json.dumps(dict(bench="classic_macro_train", target=name, seed=seed, secs=time.time() - t, ours=M.formula(d),
                           **metrics(M.mean(d["cols"], d["z"], d["link"], Xi), fn(*Xi.T), "in_ours"), **metrics(M.mean(d["cols"], d["z"], d["link"], Xe), fn(*Xe.T), "ext_ours")), default=float)
def run_macro_train(seeds):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for line in pool.imap_unordered(job_macro, [(s, n) for s in seeds for n in BC.T]): print(line, flush=True)

# ---------------------------------------------------------------- odd-term extrapolation suite (bench_odd): TabPFN, our graph model, lasso on pairwise products
GM = "/tmp/gm_model"  # origin/graph-model fab39fe (graph_eml.py, bench_unified.py) extracted unedited: git show origin/graph-model:FILE > /tmp/gm_model/FILE
def lasso_lib(X): return np.c_[X, np.stack([X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i, X.shape[1])], 1)]
def lasso_names(p): return [f"x{j + 1}" for j in range(p)] + [f"x{i + 1}*x{j + 1}" if i != j else f"x{i + 1}^2" for i in range(p) for j in range(i, p)]
def job_odd(a):
    import bench_odd as O; truth, seed = a; d = O.sim(truth, seed); X, y = d["X"], d["y"]; out = dict(bench="odd", target=truth, seed=seed)
    def put(tag, pi, pe, secs, **kw):
        out.update({f"secs_{tag}": secs} | metrics(pi, d["fi"], f"in_{tag}") | metrics(pe, d["fe"], f"ext_{tag}") | {f"{k}_{tag}": v for k, v in kw.items()})
    t = time.time(); m = tabpfn(X, y); put("tabpfn", m(d["Xi"]), m(d["Xe"]), time.time() - t)
    from sklearn.linear_model import LassoCV; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    t = time.time(); lm = make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=50000)).fit(lasso_lib(X), y); w = lm[-1].coef_; sup = {n for n, c in zip(lasso_names(10), w) if abs(c) > 1e-8}
    put("lasso", lm.predict(lasso_lib(d["Xi"])), lm.predict(lasso_lib(d["Xe"])), time.time() - t, recovered=d["lib"] is not None and sup == d["lib"], nterms=len(sup))
    sys.path.insert(0, GM); import bench_unified as BU, graph_eml as G
    t = time.time(); r = BU.fit(X, y, dict(A=None, bits=(), names=(), spec=[], secs=0.)); F, th0, _, _ = BU.evaluator(r["g"], r["state"], r["at"]); log = r["fam"] != "gaussian"
    th, c, _ = BU.lsfit(F, X, y, r["th"] if len(r["th"]) == len(th0) else th0, log_out=log)  # constants + (a, b) refit on the train data only
    pred = lambda Z: (lambda v: np.exp(np.clip(v, -700, 700)) if log else v)(np.c_[np.ones(len(Z)), F(Z, th).T] @ c)
    ok, _ = BU.check(r, d["Xg"], d["fg"], 1e-6); put("ours", pred(d["Xi"]), pred(d["Xe"]), time.time() - t, recovered=ok, key=r["key"], fam=r["fam"], mass=r["mass"])
    return json.dumps(out, default=float)
def run_odd(seeds):
    import multiprocessing as mp, bench_odd as O
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for line in pool.imap_unordered(job_odd, [(t, s) for s in seeds for t in O.TRUTHS]): print(line, flush=True)

GM2 = "/tmp/gm_v2"  # origin/graph-v2 fa6b1a6: graph_eml.py, bench_unified.py, macro_eml.py extracted unedited (git show origin/graph-v2:FILE)
def v2_fit(X, y, Xg, fg, Xs, **kw):  # v2 on train data only; domain rule (higher marginal likelihood of normal / lognormal); -> preds on Xs, recovered, key, secs
    sys.path.insert(0, GM2); import bench_unified as BU
    t = time.time(); _, d = BU.fit(X, y, "normal", **kw); ok, _ = BU.check(d, Xg, fg, 1e-6)
    return [np.broadcast_to(BU.pred(d["st"], Z), (len(Z),)) for Z in Xs], ok, BU.key(d["st"]), time.time() - t
def job_odd_v2(a):
    import bench_odd as O; truth, seed = a; d = O.sim(truth, seed); (pi, pe), ok, k, secs = v2_fit(d["X"], d["y"], d["Xg"], d["fg"], [d["Xi"], d["Xe"]], seed=seed)
    return json.dumps(dict(bench="odd_v2", target=truth, seed=seed, secs_v2=secs, recovered_v2=ok, key_v2=k, **metrics(pi, d["fi"], "in_v2"), **metrics(pe, d["fe"], "ext_v2")), default=float)
def job_classic_v2(a):
    seed, name = a; _, fn, box = BC.T[name]; lo, hi = np.array(box, float).T; rng = np.random.default_rng(seed)
    X = boxes(lo, hi, 300, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(*X.T)
    y = f + .05 * np.sqrt(np.mean(f ** 2)) * rng.standard_normal(300); Xg = boxes(lo, hi, 2000, np.random.default_rng(seed + 1000), False)
    (pi, pe), ok, k, secs = v2_fit(X, y, Xg, fn(*Xg.T), [Xi, Xe], seed=seed)
    return json.dumps(dict(bench="classic_v2", target=name, seed=seed, secs_v2=secs, recovered_v2=ok, key_v2=k, **metrics(pi, fn(*Xi.T), "in_v2"), **metrics(pe, fn(*Xe.T), "ext_v2")), default=float)
def run_v2(which, seeds):
    import multiprocessing as mp, bench_odd as O
    jobs = [(t, s) for s in seeds for t in O.TRUTHS] if which == "odd" else [(s, n) for s in seeds for n in BC.T]
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for line in pool.imap_unordered(job_odd_v2 if which == "odd" else job_classic_v2, jobs): print(line, flush=True)

# ---------------------------------------------------------------- real / paper datasets (origin/paper-benchmarks data_papers.py, TabPFN vs graph v2)
DP = "/tmp/pb"  # `git archive origin/paper-benchmarks data_papers.py data/papers`; data_papers.D patched to /tmp/pb/data/papers (only edit); srbench files fetched with its fetch URLs
def real_names():
    sys.path.insert(0, DP); import data_papers as P
    return [n for n in P.NAMES if n.startswith("feynman")][::6] + [n for n in P.NAMES if n.startswith("strogatz")] + ["diabetes", "prostate", "riboflavin"]  # 20 Feynman (every 6th), 14 Strogatz, 3 sparse
def v2_pred(X, y, Xs, seed):
    sys.path.insert(0, GM2); import bench_unified as BU
    t = time.time(); _, d = BU.fit(X, y, "normal", seed=seed); return [np.broadcast_to(BU.pred(d["st"], Z), (len(Z),)) for Z in Xs], BU.key(d["st"]), time.time() - t
def job_real(a):
    import sympy as sp; name, split = a; sys.path.insert(0, DP); import data_papers as P
    X, y, truth, meta = P.load(name); rng = np.random.default_rng(0); n = min(1000, len(y)); sub = rng.choice(len(y), n, replace=False); X, y = X[sub], y[sub]
    if split == "ext":  # truth sets: train N=n points in the lower 70% box of each input range (resampled through the truth), test 2000 in the upper 30% box
        cols = meta["cols"]; syms = sp.symbols(cols, real=True); f = sp.lambdify(syms, sp.sympify(truth.replace("ln(", "log("), locals=dict(zip(cols, syms))), "numpy")
        fn = lambda Z: np.broadcast_to(np.asarray(f(*Z.T), float), (len(Z),)); assert np.abs(fn(X) - y).max() < 1e-3 * np.abs(y).max(), (name, np.abs(fn(X) - y).max())
        lo, hi = X.min(0), X.max(0); X = boxes(lo, hi, n, rng, False); y = fn(X); Xte = boxes(lo, hi, 2000, rng, True); yte = fn(Xte); kind = "ext"
    else:
        perm = np.random.default_rng(split).permutation(n); k = int(.8 * n); X, Xte, y, yte = X[perm[:k]], X[perm[k:]], y[perm[:k]], y[perm[k:]]; kind = "in"
    t = time.time(); m = tabpfn(X, y); pt = m(Xte); st = time.time() - t; (pv,), key, sv = v2_pred(X, y, [Xte], split if split != "ext" else 0)
    return json.dumps(dict(bench="real", dataset=name, kind=kind, split=str(split), n_train=len(y), p=X.shape[1], secs_tabpfn=st, secs_v2=sv, key_v2=key, **metrics(pt, yte, "tabpfn"), **metrics(pv, yte, "v2")), default=float)
def run_real(seeds):  # resumable (skips rows already in results/fm_tabpfn_real.jsonl); a killed worker raises BrokenProcessPool instead of hanging
    from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp
    names = real_names(); jobs = [(n, "ext") for n in names if n.startswith(("feynman", "strogatz"))] + [(n, s) for s in seeds for n in names if n != "riboflavin"] + [("riboflavin", s) for s in seeds]
    done = {(r["dataset"], r["split"]) for r in map(json.loads, open("results/fm_tabpfn_real.jsonl"))}; jobs = [j for j in jobs if (j[0], str(j[1])) not in done]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 3)), mp_context=mp.get_context("spawn")) as ex, open("results/fm_tabpfn_real.jsonl", "a") as out:
        for fu in as_completed([ex.submit(job_real, j) for j in jobs]): out.write(fu.result() + "\n"); out.flush()

def table_real():
    import pandas as pd
    d = pd.DataFrame(map(json.loads, open("results/fm_tabpfn_real.jsonl"))); d["grp"] = d.dataset.str.split("_").str[0].where(d.dataset.str.startswith(("feynman", "strogatz")), "sparse")
    for kind, g in d.groupby("kind"):
        g = g.groupby(["grp", "dataset"], as_index=False).agg(n=("split", "count"), r2_tabpfn=("r2_tabpfn", "median"), r2_v2=("r2_v2", "median"), s_tabpfn=("secs_tabpfn", "median"), s_v2=("secs_v2", "median"))
        g["winner"] = np.where(g.r2_v2 > g.r2_tabpfn + .01, "v2", np.where(g.r2_tabpfn > g.r2_v2 + .01, "TabPFN", "tie(<.01)"))
        print(f"\n### {kind}-range (median R2 over the finished splits)\n" + g.round(3).to_markdown(index=False)); print(g.groupby("grp").winner.value_counts().unstack(fill_value=0).to_markdown())

if __name__ == "__main__":
    cmd = sys.argv[1]; seeds = range(int(sys.argv[2]) if sys.argv[2:3] and sys.argv[2].isdigit() else 3)
    if cmd in ("table", "plot", "table_real"): dict(table=table, plot=plot, table_real=table_real)[cmd](); sys.exit()
    dict(real=run_real, odd_v2=lambda sd: run_v2("odd", sd), classic_v2=lambda sd: run_v2("classic", sd), odd=run_odd, macro_train=run_macro_train, classic=run_classic, autofe=run_autofe, lin=run_lin)[cmd](seeds)
