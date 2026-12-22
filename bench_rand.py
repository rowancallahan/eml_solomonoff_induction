"""Randomized-truth dev loop (DEV seeds 0..899,999; VAL seeds only with --val; the frozen holdout is not read).
usage: SHARD=k/n python bench_rand.py rand|classic N0 N1 > results/rand_*.jsonl.   Inputs x ~ U(.5, 3) (laws: their own box); Xt in range, Xe extrapolated.
Strict = the MAP structure refit to the noiseless f on Xt matches to 1e-6 (bench_unified.check) with no more roots than true terms (laws: no count); numeric = refit max error < 1%."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, types, hashlib, subprocess, itertools, time, numpy as np
from sklearn.linear_model import LassoCV
import bench_classic as BC
from bench_unified import fit, check, key, pred, emit, shard
P, NS, SNRS, LO, HI, HE = (3, 10, 50, 100), (50, 200, 1000), (2, 5, 10, 50), .5, 3., 4.
NOISE = ("normal", "hetero1", "hetero|f|", "t3", "lognormal", "poisson", "nb2", "nb10", "gamma5")
FIT = dict(normal="normal", hetero1="normal", t3="normal", lognormal="lognormal", poisson="poisson", nb2="poisson", nb10="poisson", gamma5="normal", **{"hetero|f|": "normal"})
FUNC = ("sparse_lin", "lin_odd", "law", "mult_log", "rational", "periodic")
HNAME, HSEED = set(), set()  # holdout names / seeds: only loaded with HOLDOUT_CHECK=1 (reads the manifest); by default nothing of the holdout is read
if os.environ.get("HOLDOUT_CHECK"):
    _b = subprocess.run(["git", "show", "origin/holdout:data/holdout/manifest.json"], capture_output=True, check=True).stdout
    assert hashlib.sha256(_b).hexdigest().startswith("f88a9b1d"); _H = json.loads(_b)["datasets"]; HNAME, HSEED = {d["name"] for d in _H} | {d["truth"] for d in _H}, {d["seed"] for d in _H}; del _b, _H
VAL = "--val" in sys.argv  # DEV seeds 0..899,999; with --val exactly the VAL ranges, nothing else
def seed_ok(seed, gen): return seed in dict(rand=range(901_000, 901_200), classic=range(902_000, 902_100))[gen] if VAL else 0 <= seed < 900_000
assert not HNAME & set(BC.T), "classic law in holdout"

def odd(rng, p):  # one odd term: (kind, f(X), string)
    i, j, k = rng.choice(p, 3, replace=False); c = rng.choice([-1, 1]) * rng.uniform(.3, 3); s = lambda e: f"{c:.3g}*{e}"
    t = rng.choice(["prod", "ratio", "exp", "ln", "pow", "hill", "grav", "sin"]); r, a, n, K, w = rng.choice([-1, 1]) * rng.uniform(.3, 1), rng.choice([-2, -1, .5, 2, 3]), rng.choice([1, 2, 3]), rng.uniform(.8, 2), rng.uniform(1, 3)
    return t, {"prod": (lambda X: c * X[:, i] * X[:, j], s(f"x{i+1}*x{j+1}")), "ratio": (lambda X: c * X[:, i] / X[:, j], s(f"x{i+1}/x{j+1}")), "exp": (lambda X: c * np.exp(r * X[:, i]), s(f"exp({r:.3g}*x{i+1})")),
               "ln": (lambda X: c * np.log(X[:, i]), s(f"ln(x{i+1})")), "pow": (lambda X: c * X[:, i] ** a, s(f"x{i+1}^{a}")), "hill": (lambda X: c * X[:, i] ** n / (K ** n + X[:, i] ** n), s(f"x{i+1}^{n}/({K:.3g}^{n}+x{i+1}^{n})")),
               "grav": (lambda X: c * X[:, i] * X[:, j] / X[:, k] ** 2, s(f"x{i+1}*x{j+1}/x{k+1}^2")), "sin": (lambda X: c * np.sin(w * X[:, i]), s(f"sin({w:.3g}*x{i+1})"))}[t]

def jitter(f, rng):  # every float constant and every int > 4 times exp(U(-.7, .7)) (small ints are exponents / 2 S-type prefactors), plus an overall amplitude
    m = lambda x: x * np.exp(rng.uniform(-.7, .7)) if type(x) is float or type(x) is int and x > 4 else x; a = np.exp(rng.uniform(-.7, .7))
    g = types.FunctionType(f.__code__.replace(co_consts=tuple(map(m, f.__code__.co_consts))), f.__globals__); return lambda *x: a * g(*x)

def law(rng, pad=0):  # rand_classic draw: (f(X), box, string, terms); prob .3 adds one random linear term (dropping a term is not implemented)
    name = list(BC.T)[rng.integers(len(BC.T))]; _, f, box = BC.T[name]; g = jitter(f, rng); d = len(box); box = box + [(LO, HI)] * pad
    if rng.random() < .3: j, c = rng.integers(d), rng.choice([-1, 1]) * rng.uniform(.3, 3); return (lambda X: g(*X[:, :d].T) + c * X[:, j]), box, f"jitter[{name}] + {c:.3g}*x{j+1}", [name, f"x{j+1}"]
    return (lambda X: g(*X[:, :d].T)), box, f"jitter[{name}]", [name]

def draw(seed, fam=None):
    assert seed_ok(seed, "classic" if fam == "law" else "rand") and seed not in HSEED, seed; rng = np.random.default_rng([seed, 31]); fam = fam or FUNC[rng.integers(6)]; nf, snr, N = NOISE[rng.integers(9)], int(rng.choice(SNRS)), int(rng.choice(NS))
    p = int(rng.choice(P)) if fam != "law" else None; T, kinds = [], []
    lin = lambda k: [(lambda X, j=j, c=c: c * X[:, j], f"{c:.3g}*x{j+1}") for j, c in zip(rng.choice(p, k, replace=False), rng.choice([-1, 1], k) * rng.uniform(.3, 3, k))]
    if fam == "law": f0, box, s, terms = law(rng, pad=int(rng.choice([0, 0, 2, 7]))); p = len(box)
    else:
        box = [(LO, HI)] * p
        if fam == "sparse_lin": T = lin(rng.integers(1, min(5, p) + 1))
        if fam == "lin_odd": T = lin(rng.integers(0, min(5, p) + 1)); O = [odd(rng, p) for _ in range(rng.integers(1, 3))]; kinds = [str(o[0]) for o in O]; T += [o[1] for o in O]
        if fam == "mult_log":
            V = rng.choice(p, rng.integers(1, 4), replace=False); A = rng.choice([-2, -1, -.5, .5, 1, 2, 3], len(V)); c = rng.uniform(.5, 3)
            T = [(lambda X: c * np.prod(X[:, V] ** A, 1), f"{c:.3g}*" + "*".join(f"x{v+1}^{a}" for v, a in zip(V, A)))]
        if fam in ("rational", "periodic"): kinds = ["hill" if fam == "rational" else "sin"]; o = odd(rng, p)
        while fam in ("rational", "periodic") and o[0] != kinds[0]: o = odd(rng, p)
        if fam in ("rational", "periodic"): T = [o[1]] + lin(rng.integers(0, 3))
        f0 = lambda X: sum(t(X) for t, _ in T); s = " + ".join(t for _, t in T); terms = [t for _, t in T]
    lo, hi = np.array(box, float).T; U = lambda n, a, b: rng.uniform(a, b, (n, p)); X, Xt, Xe = U(N, lo, hi), U(2000, lo, hi), U(2000, hi, hi + (HE - HI) / (HI - LO) * (hi - lo))
    b0 = rng.uniform(-3, 3) * (fam not in ("law", "mult_log")); F = np.concatenate([f0(Z) for Z in (X, Xt, Xe)])
    if (FIT[nf] != "normal" or nf == "gamma5") and np.nanmin(F) + b0 <= 0: b0 += .5 * np.nanstd(F) - np.nanmin(F) - b0  # positive mean where the family needs it
    f, ft, fe = (f0(Z) + b0 for Z in (X, Xt, Xe)); sd = np.std(f) / snr; e = rng.standard_normal(N); s = f"{s} + {b0:.3g}" if b0 else s
    if FIT[nf] == "poisson": a = snr ** 2 * f.mean() / f.var(); f, ft, fe = a * f, a * ft, a * fe; s = f"{a:.3g}*({s})"
    y = {"normal": lambda: f + sd * e, "hetero1": lambda: f + sd * (1 + np.abs(f)) / np.mean(1 + np.abs(f)) * e, "hetero|f|": lambda: f + sd * np.abs(f) / np.mean(np.abs(f)) * e,
         "t3": lambda: f + sd / np.sqrt(3) * rng.standard_t(3, N), "lognormal": lambda: f * np.exp(np.std(f) / f.mean() / snr * e), "gamma5": lambda: rng.gamma(5, f / 5),
         "poisson": lambda: rng.poisson(f).astype(float), "nb2": lambda: rng.negative_binomial(2, 2 / (2 + f)).astype(float), "nb10": lambda: rng.negative_binomial(10, 10 / (10 + f)).astype(float)}[nf]()
    assert s not in HNAME and np.isfinite(y).all() and np.isfinite(ft).all(), (seed, s)
    return dict(X=X, y=y, Xt=Xt, Xe=Xe, ft=ft, fe=fe, truth=s, terms=terms, meta=dict(seed=seed, fam=fam, noise_family=nf, snr=snr if nf != "gamma5" else "shape5", N=N, p=p, odd=kinds))

def sim_rand(seed): return draw(seed)
def rand_classic(seed): return draw(seed, "law")

def r2(mu, f): return float(1 - np.mean((mu - f) ** 2) / np.var(f)) if np.isfinite(mu).all() and np.isfinite(f).all() else None
def lasso(D, pairs):  # LassoCV on x (and all x_i x_j); strict / numeric = its support refit by OLS to the noiseless f on Xt
    X, Xt, Xe, ft, fe = D["X"], D["Xt"], D["Xe"], D["ft"], D["fe"]; I = list(itertools.combinations(range(X.shape[1]), 2)) if pairs else []
    L = lambda Z: np.c_[Z, np.stack([Z[:, i] * Z[:, j] for i, j in I], 1)] if I else Z; t = time.time(); m = LassoCV(cv=5, n_jobs=1).fit(L(X), D["y"]); S = np.flatnonzero(m.coef_)
    A = np.c_[np.ones(len(Xt)), L(Xt)[:, S]]; err = np.abs(A @ np.linalg.lstsq(A, ft, rcond=None)[0] - ft).max() / np.abs(ft).max()
    return dict(strict=bool(err < 1e-6 and len(S) <= len(D["terms"])), numeric=bool(err < .01), K=len(S), r2_in=r2(m.predict(L(Xt)), ft), r2_ex=r2(m.predict(L(Xe)), fe), secs=round(time.time() - t, 1))

def nroots(terms, top): return terms[0].count("x") if top and len(terms) == 1 and "(" not in terms[0] else len(terms)  # c prod x^a is one root, or one ln(x) root per input under the exp top

def run(gen, a, b):
    for seed in shard(range(int(a), int(b))):
        D = (sim_rand if gen == "rand" else rand_classic)(seed); g, d = fit(D["X"], D["y"], FIT[D["meta"]["noise_family"]], seed=seed); out = dict(D["meta"], suite="rand_" + gen, truth=D["truth"], terms=D["terms"], fit_noise=FIT[D["meta"]["noise_family"]])
        for pre, r in (("", g), ("rule_", d)):
            ok, info = check(r, D["Xt"], D["ft"], 1e-6); st = r["st"]; strict = ok and (D["meta"]["fam"] == "law" or len(st.trees) <= nroots(D["terms"], st.top))
            ce = float(np.max(np.abs(np.array(info["est"]) - info["v"]) / np.maximum(np.abs(info["v"]), 1e-12))) if strict else None
            out |= {pre + k: v for k, v in dict(strict=strict, numeric=bool(info and info["maxerr"] < .01), maxerr=info and info["maxerr"], coef_relerr=ce, key=key(st)[:300], K=len(st.trees), lp=round(st.lp, 2),
                                                r2_in=r2(pred(st, D["Xt"]), D["ft"]), r2_ex=r2(pred(st, D["Xe"]), D["fe"]), secs=round(r["secs"], 1), expanded=r["expanded"]).items()}
        emit(out | dict(rule_noise=d["noise"], lasso=lasso(D, False), lasso_pairs=lasso(D, D["X"].shape[1] <= 50)))

def stub(gen, seed, status):  # v2 exceeded the per-draw budget (timeout / memory): a failed row with the baselines
    D = (sim_rand if gen == "rand" else rand_classic)(int(seed)); emit(dict(D["meta"], suite="rand_" + gen, truth=D["truth"], terms=D["terms"], status=status, strict=False, numeric=False, rule_strict=False, rule_numeric=False,
                                                                            rule_r2_in=None, rule_r2_ex=None, rule_coef_relerr=None, rule_secs=None, rule_noise=None, lasso=lasso(D, False), lasso_pairs=lasso(D, D["X"].shape[1] <= 50)))

if VAL: sys.argv.remove("--val")
if __name__ == "__main__": (stub if sys.argv[1] == "stub" else run)(*sys.argv[2:5] if sys.argv[1] == "stub" else sys.argv[1:4])
