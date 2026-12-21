"""Benchmark for autofe.py: all-linear + <= 2 special terms. usage:
  python bench_autofe.py run TRUTH [P N] > results/autofe_TRUTH.jsonl   (10 seeds x p {5,10} x N {200,1000} x SNR {10,2})
  python bench_autofe.py table | plot
Baselines: OLS (linear), LassoCV and pysindy STLSQ on linear + pairwise products/ratios + squares + exp(+-x) + ln x,
statsmodels GLM with the true features (oracle). Poisson / gravity baselines are fit on log(y + .5) / log y (generous)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, itertools, warnings, numpy as np, statsmodels.api as sm
from fractions import Fraction
import autofe as A
warnings.filterwarnings("ignore")
TRUTHS = ["linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "poisson-size", "gravity", "control", "single-exp-sat"]
C4 = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]

def sim(truth, p, N, snr, seed, Nt=2000):
    """Returns X, y, Xt, ft (noiseless test mean), yt, fam, true dict(link, blk, coef {key: value}, fixed {key: Fraction}, feats {key: fn})."""
    r = np.random.default_rng([seed, p, N, snr, TRUTHS.index(truth)]); n = N + Nt
    if truth == "control":  # skewed, correlated design: curvature in x is easy to hallucinate
        Z = r.multivariate_normal(np.zeros(p), .6 + .4 * np.eye(p), n); X = np.exp(.5 * Z)
    else: X = r.uniform(.5, 3, (n, p))
    if truth == "gravity": X[:, :2], X[:, 2] = r.uniform(1, 5, (n, 2)), r.uniform(1, 3, n)
    if truth == "poisson-size": X[:, -1] = np.exp(r.uniform(np.log(.5), np.log(20), n))  # library size = last column
    lin = lambda k, lo, hi, excl=(): {f"x{j + 1}": float(r.choice([-1, 1]) * r.uniform(lo, hi))
                                      for j in r.choice([j for j in range(p) if j not in excl], k, replace=False)}
    k = 3 if p == 5 else 5; fam, link, blk, fixed, a = "gaussian", "id", "x", {}, 1.
    feat = {f"x{j + 1}": (lambda j: lambda X: X[:, j])(j) for j in range(p)}
    feat |= {"x1·x2": lambda X: X[:, 0] * X[:, 1], "x3/x4": lambda X: X[:, 2] / X[:, 3], "exp(c·x5)": lambda X: np.exp(-.7 * X[:, 4]),
             "ln x2": lambda X: np.log(X[:, 1]), "exp(c·x1)": lambda X: np.exp(.8 * X[:, 0]), f"ln x{p}": lambda X: np.log(X[:, p - 1]),
             "ln x1": lambda X: np.log(X[:, 0]), "ln x3": lambda X: np.log(X[:, 2])}
    coef = dict(linear=lin(k, .5, 1.5), control=lin(k, .5, 1.5), single_exp={"exp(c·x1)": 2.},
                gravity={"ln x1": 1., "ln x2": 1., "ln x3": -2.})
    coef = coef.get(truth.replace("-", "_"), lin(k, .5, 1.5) | {"lin+x1x2": {"x1·x2": 1.5}, "lin+x3/x4": {"x3/x4": 2.}, "lin+exp": {"exp(c·x5)": 2.},
                                                                 "lin+ln": {"ln x2": 2.}, "poisson-size": {}}.get(truth, {}))
    if truth == "single-exp-sat": coef, a, feat["exp(c·x1)"] = {"exp(c·x1)": -4.}, 5., lambda X: np.exp(-1.2 * X[:, 0])  # saturating
    if truth == "poisson-size":
        fam, link, coef = "poisson", "log", lin(k, .15, .4, excl=(p - 1,)) | {f"ln x{p}": 1.}; fixed = {f"ln x{p}": Fraction(1)}
    if truth == "gravity": link, blk, a, fixed = "log", "ln", np.log(6.674), {k_: Fraction(v).limit_denominator(4) for k_, v in coef.items()}
    eta = lambda X: a + sum(v * feat[k_](X) for k_, v in coef.items())
    if fam == "poisson":
        e = eta(X); a += np.log(snr * 2) - np.median(e); mu = np.exp(eta(X)); y = r.poisson(mu).astype(float)  # SNR 10 / 2 -> median count 20 / 4
    else:
        f = eta(X) if link == "id" else np.exp(eta(X)); y = f + r.normal(0, f[:N].std() / snr, n); mu = f
    true = dict(link=link, blk=blk, coef=coef, fixed=fixed, a=a, feats=[feat[k_] for k_ in coef], keys=list(coef))
    return X[:N], y[:N], X[N:], mu[N:], y[N:], fam, true

def blibrary(X):  # brute-force feature library for the baselines
    p = X.shape[1]; F = {f"x{j + 1}": X[:, j] for j in range(p)}
    F |= {f"x{i + 1}·x{j + 1}": X[:, i] * X[:, j] for i, j in itertools.combinations(range(p), 2)}
    F |= {f"x{i + 1}/x{j + 1}": X[:, i] / X[:, j] for i, j in itertools.permutations(range(p), 2) if X[:, j].min() > 0}
    F |= {f"x{j + 1}^2": X[:, j] ** 2 for j in range(p)} | {f"exp(+x{j + 1})": np.exp(X[:, j]) for j in range(p)}
    F |= {f"exp(-x{j + 1})": np.exp(-X[:, j]) for j in range(p)} | {f"ln x{j + 1}": np.log(X[:, j]) for j in range(p) if X[:, j].min() > 0}
    return list(F), np.stack(list(F.values()), 1)

bkey = lambda k: k.replace("exp(+", "exp(c·").replace("exp(-", "exp(c·")
def score_run(keys, coef, pred, true, ft, yt, fam, ci=None):  # keys: selected feature keys; coef: {key: value}; ci: {key: (lo, hi)}
    tk = set(true["keys"]); sel = {bkey(k) for k in keys}; spec = lambda S: {k for k in S if not (k.startswith("x") and k[1:].isdigit())}
    est = np.array([coef.get(k, 0.) for k in true["keys"]]); tv = np.array([true["coef"][k] for k in true["keys"]])
    with np.errstate(all="ignore"):
        r = dict(exact=sel == tk, special_ok=spec(sel) == spec(tk), false_special=len(spec(sel) - spec(tk)) > 0,
                 rmse=float(np.sqrt(np.mean((est - tv) ** 2))), r2=float(1 - np.mean((pred - ft) ** 2) / np.var(ft)))
        if fam == "poisson": mu = np.maximum(pred, 1e-9); r["dev"] = float(2 * np.mean(np.where(yt > 0, yt * np.log(yt / mu), 0) - (yt - mu)))
    if ci is not None: r["cover"] = [bool(lo - 1e-12 <= true["coef"][k] <= hi + 1e-12) for k, (lo, hi) in ci.items() if k in tk]
    return r

def run_ours(X, y, Xt, ft, yt, fam, true):
    t = time.time(); o = A.fit(X, y, fam); m = o["models"][0]; ok = m["link"] == true["link"] and m["blk"] == true["blk"]
    keys = m["keys"] if ok else m["keys"] + ["<wrong link>"]
    snapped = {k: m["fixed"][i] for i, k in enumerate(m["keys"]) if i in m["fixed"]}
    coef = {k: m["coef"][i + 1] for i, k in enumerate(m["keys"])} if ok else {}
    ci = {k: (m["coef"][i + 1] - 1.645 * m["sd"][i + 1], m["coef"][i + 1] + 1.645 * m["sd"][i + 1]) for i, k in enumerate(m["keys"])} if ok else {}
    r = score_run(keys, coef, A.predict(m, Xt), true, ft, yt, fam, ci)
    r["exact"] &= all(snapped.get(k) == v for k, v in true["fixed"].items()); r["snapped_ok"] = all(snapped.get(k) == v for k, v in true["fixed"].items())
    tk = set(true["keys"]); tl = [q["lp"] for q in o["all"] if q["link"] == true["link"] and q["blk"] == true["blk"] and {A.key(s) for s in q["feats"]} == tk]
    r["truth_gap"] = max(q["lp"] for q in o["all"]) - max(tl) if tl else np.inf  # > 0: posterior prefers another model; inf: truth never scored (search failure)
    sp = {k: v for k, v in o["pip"].items() if not (k.startswith("x") and k[1:].isdigit())}
    return r | dict(secs=time.time() - t, top=A.describe(m), mass=m["mass"], fmass=m["fmass"], link=o["link"], n_models=o["n_models"],
                    pip={k: round(v, 4) for k, v in o["pip"].items() if v > 1e-3}, max_false_special_pip=max([v for k, v in sp.items() if k not in true["keys"]], default=0),
                    top3=[(round(q["mass"], 4), A.describe(q)) for q in o["models"][:3]])

def run_baselines(X, y, Xt, ft, yt, fam, true):
    from sklearn.linear_model import LassoCV
    from pysindy.optimizers import STLSQ
    tr = (lambda v: np.log(v + .5)) if fam == "poisson" else (lambda v: np.log(np.maximum(v, .05 * v.max()))) if true["link"] == "log" else (lambda v: v)
    inv = (lambda e: np.exp(e)) if (fam == "poisson" or true["link"] == "log") else (lambda e: e); z = tr(y); out = {}
    t = time.time(); M = np.c_[np.ones(len(y)), X]; res = sm.OLS(z, M).fit()  # OLS on the linear block
    sel = [f"x{j + 1}" for j in range(X.shape[1]) if abs(res.tvalues[j + 1]) > 1.96]
    out["ols"] = score_run(sel, {f"x{j + 1}": res.params[j + 1] for j in range(X.shape[1])}, inv(np.c_[np.ones(len(Xt)), Xt] @ res.params), true, ft, yt, fam) | dict(secs=time.time() - t)
    names, F = blibrary(X); _, Ft = blibrary(Xt); m, s = F.mean(0), F.std(0)
    t = time.time(); las = LassoCV(cv=5, random_state=0, max_iter=20000, n_jobs=1).fit((F - m) / s, z); b = las.coef_ / s
    pick = lambda b: {bkey(n): v for n, v in zip(names, b) if v != 0}
    out["lasso"] = score_run([n for n, v in zip(names, b) if v != 0], pick(b), inv(las.predict((Ft - m) / s)), true, ft, yt, fam) | dict(secs=time.time() - t, nnz=int((b != 0).sum()))
    t = time.time(); Z = (F - m) / s; zc = (z - z.mean()) / z.std(); fold = np.arange(len(y)) % 5; grid = (.005, .01, .02, .05, .1, .2)
    cv = [np.mean([np.mean((zc[fold == f] - Z[fold == f] @ STLSQ(threshold=th).fit(Z[fold != f], zc[fold != f]).coef_.ravel()) ** 2) for f in range(5)]) for th in grid]
    bs = STLSQ(threshold=grid[int(np.argmin(cv))]).fit(Z, zc).coef_.ravel() * z.std() / s; a0 = z.mean() - m @ bs
    out["stlsq"] = score_run([n for n, v in zip(names, bs) if v != 0], pick(bs), inv(a0 + Ft @ bs), true, ft, yt, fam) | dict(secs=time.time() - t)
    t = time.time(); Mo = np.c_[np.ones(len(y)), np.stack([f(X) for f in true["feats"]], 1)]; Mt = np.c_[np.ones(len(Xt)), np.stack([f(Xt) for f in true["feats"]], 1)]
    fm = sm.families.Poisson() if fam == "poisson" else sm.families.Gaussian(sm.families.links.Log() if true["link"] == "log" else sm.families.links.Identity())
    start = np.linalg.lstsq(Mo, z, rcond=None)[0]; g = sm.GLM(y, Mo, family=fm).fit(start_params=start, maxiter=200); ci = g.conf_int(.1)
    out["oracle"] = score_run(true["keys"], dict(zip(true["keys"], g.params[1:])), g.predict(Mt), true, ft, yt, fam,
                              {k: tuple(ci[i + 1]) for i, k in enumerate(true["keys"])}) | dict(secs=time.time() - t)
    return out

def run(truth, ps=(5, 10), Ns=(200, 1000), seeds=range(10)):
    for p, N, snr, seed in itertools.product(ps, Ns, (10, 2), seeds):
        X, y, Xt, ft, yt, fam, true = sim(truth, p, N, snr, seed)
        row = dict(truth=truth, p=p, N=N, snr=snr, seed=seed, true={k: float(v) for k, v in true["coef"].items()}, ours=run_ours(X, y, Xt, ft, yt, fam, true)) | run_baselines(X, y, Xt, ft, yt, fam, true)
        print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)

def load():
    import glob
    return [json.loads(l) for f in sorted(glob.glob("results/autofe_*.jsonl")) for l in open(f)]

METHODS = ["ours", "lasso", "stlsq", "ols"]
def table():
    R = load(); pct = lambda v: f"{np.mean(v):.2f}"; med = lambda v: f"{np.median(v):.3g}"
    print("| truth | " + " | ".join(f"{m}: exact / special ok" for m in METHODS) + " | ours false special | n |\n|---" * 1 + "|---" * (len(METHODS) + 2) + "|")
    for t in TRUTHS:
        g = [r for r in R if r["truth"] == t]
        if g: print(f"| {t} | " + " | ".join(f"{pct([r[m]['exact'] for r in g])} / {pct([r[m]['special_ok'] for r in g])}" for m in METHODS)
                    + f" | {pct([r['ours']['false_special'] for r in g])} | {len(g)} |")
    print("\nours exact recovery by (p, N, SNR):\n| truth | " + " | ".join(f"p{p} N{N} s{s}" for p in (5, 10) for N in (200, 1000) for s in (10, 2)) + " |\n" + "|---" * 9 + "|")
    for t in TRUTHS:
        g = [r for r in R if r["truth"] == t]
        if g: print(f"| {t} | " + " | ".join(f"{np.mean([r['ours']['exact'] for r in g if (r['p'], r['N'], r['snr']) == c]):.1f}" if any((r['p'], r['N'], r['snr']) == c for r in g) else "–"
                                               for c in itertools.product((5, 10), (200, 1000), (10, 2))) + " |")
    print("\n| truth | coef RMSE median: ours / oracle / lasso / stlsq / ols | 90% coverage: ours (exact runs) / oracle | held-out R² median: ours / oracle / lasso / stlsq / ols | Poisson dev: ours / oracle / lasso | s/run: ours / lasso / stlsq |\n" + "|---" * 6 + "|")
    for t in TRUTHS:
        g = [r for r in R if r["truth"] == t]
        if not g: continue
        cov = lambda m, gg: f"{np.mean(sum((r[m].get('cover', []) for r in gg), [])):.2f}" if sum((r[m].get('cover', []) for r in gg), []) else "–"
        dev = " / ".join(med([r[m]["dev"] for r in g]) for m in ("ours", "oracle", "lasso")) if "dev" in g[0]["ours"] else "–"
        print(f"| {t} | " + " / ".join(med([r[m]["rmse"] for r in g]) for m in ["ours", "oracle", "lasso", "stlsq", "ols"]) + f" | {cov('ours', [r for r in g if r['ours']['exact']])} / {cov('oracle', g)} | "
              + " / ".join(f"{np.median([r[m]['r2'] for r in g]):.4f}" for m in ["ours", "oracle", "lasso", "stlsq", "ols"]) + f" | {dev} | " + " / ".join(f"{np.median([r[m]['secs'] for r in g]):.2f}" for m in ("ours", "lasso", "stlsq")) + " |")
    lin = [r for r in R if r["truth"] in ("linear", "control")]
    print(f"\nfalse special term in MAP (linear + control, {len(lin)} runs): ours {np.mean([r['ours']['false_special'] for r in lin]):.3f}, lasso {np.mean([r['lasso']['false_special'] for r in lin]):.3f}, "
          f"stlsq {np.mean([r['stlsq']['false_special'] for r in lin]):.3f}; ours max PIP of any false special: median {np.median([r['ours']['max_false_special_pip'] for r in lin]):.3f}, "
          f"90th pct {np.quantile([r['ours']['max_false_special_pip'] for r in lin], .9):.3f}; lasso median nnz {np.median([r['lasso']['nnz'] for r in lin]):.0f}")

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    R = load(); fig, ax = plt.subplots(2, 2, figsize=(15, 11)); ax = ax.ravel()
    H = np.array([[np.mean([r[m]["exact"] for r in R if r["truth"] == t]) for m in METHODS] + [np.mean([r["ours"]["special_ok"] for r in R if r["truth"] == t])] for t in TRUTHS])
    ax[0].imshow(H, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", C4[0]]), vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(H): ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > .6 else "black", fontsize=9)
    ax[0].set_xticks(range(5), ["autofe\n(exact)", "LassoCV", "STLSQ", "OLS", "autofe\n(specials only)"]); ax[0].set_yticks(range(len(TRUTHS)), TRUTHS)
    ax[0].set_title(f"(a) exact structure recovery (MAP), {len(R) // len(TRUTHS)} runs per truth")
    X, y, Xt, ft, yt, fam, true = sim("lin+x1x2", 10, 1000, 2, 0); o = A.fit(X, y, fam); pip = sorted(o["pip"].items(), key=lambda kv: -kv[1])[:16]
    ax[1].bar(range(len(pip)), [v for _, v in pip], color=[C4[0] if k in true["keys"] else C4[1] for k, _ in pip])
    ax[1].set_xticks(range(len(pip)), [k for k, _ in pip], rotation=60, fontsize=8); ax[1].axhline(.5, c="gray", lw=.8, ls=":")
    ax[1].set(ylabel="posterior inclusion probability", title="(b) PIPs, linear + 1.5·x1·x2 (p=10, N=1000, SNR 2); blue = true")
    for t, c in zip(TRUTHS, itertools.cycle(C4)):
        g = [r for r in R if r["truth"] == t]; ax[2].scatter([r["oracle"]["rmse"] for r in g], [r["ours"]["rmse"] for r in g], s=10, alpha=.5, color=c, label=t,
                                                              marker="o" if TRUTHS.index(t) < 4 else "^" if TRUTHS.index(t) < 8 else "s")
    ax[2].plot([1e-4, 3], [1e-4, 3], c="gray", lw=.8); ax[2].set(xscale="log", yscale="log", xlabel="oracle GLM (true features) coefficient RMSE", ylabel="autofe coefficient RMSE (MAP; absent term = 0)",
                                                                    title="(c) coefficient recovery vs oracle, every run"); ax[2].legend(fontsize=7, frameon=False, ncol=2)
    X, y, Xt, ft, yt, fam, true = sim("poisson-size", 10, 1000, 2, 0); o = A.fit(X, y, fam); m = o["models"][0]; size = X[:, -1]
    rate = A.predict(m, X) / size; ax[3].scatter(rate, y / size, s=8, alpha=.4, color=C4[0], label="observed y / size")
    ax[3].plot(np.sort(rate), np.sort(rate), c=C4[1], lw=2, label="fitted rate exp(a + Xβ)"); ax[3].set(xscale="log", yscale="symlog", xlabel="fitted rate per unit size", ylabel="y / size")
    ax[3].set_title("(d) Poisson, size offset (p=10, N=1000, median count 4)\n" + A.describe(m).replace(" + ", "\n + ", 3)[:220], fontsize=8); ax[3].legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/autofe.png", dpi=130)

def check():  # clean cases: the exp special with its true rate must have the top evidence, ahead of every other special set
    for truth, snr, c in [("single-exp", 1000, .8), ("lin+exp", 100, -.7), ("lin+exp", 1000, -.7)]:
        X, y, Xt, ft, yt, fam, true = sim(truth, 5, 1000, snr, 0); o = A.fit(X, y, fam); best = {}
        for q in o["all"]: k = tuple(sorted(A.key(s) for s in q["feats"] if s["kind"] != "x")); best[k] = max(best.get(k, -np.inf), q["lp"])
        tk = tuple(sorted(k for k in true["keys"] if not (k[0] == "x" and k[1:].isdigit()))); m = o["models"][0]; cs = [s["c"] for s in m["feats"] if s["kind"] == "exp"]
        assert tuple(sorted(A.key(s) for s in m["feats"] if s["kind"] != "x")) == tk, (truth, snr, m["keys"])
        assert all(best[tk] > v for k, v in best.items() if k != tk), (truth, snr, sorted(best.items(), key=lambda kv: -kv[1])[:3])
        assert abs(cs[0] - c) < .05 * abs(c), (truth, snr, cs); print("ok", truth, snr, f"c={cs[0]:.3f}", f"margin over runner-up {best[tk] - max(v for k, v in best.items() if k != tk):.1f} nats")
if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    if sys.argv[1] in ("table", "plot"): globals()[sys.argv[1]]()
    if sys.argv[1] == "run": run(sys.argv[2], *([(int(sys.argv[3]),), (int(sys.argv[4]),)] if len(sys.argv) > 3 else []))
