"""Like-for-like cells: classic laws, {original, jittered} constants x {classic suite, rand_classic} conditions, and one condition at a time.
usage: python rand_like.py CELL INDEX (one row on stdout).  Same v2 call (bench_unified.fit) and same criterion (bench_unified.check, 1e-6 on 2000 noiseless points of the box) in every cell.
 orig_rand  INDEX = seed 50000..50119: the rand_classic draw of that seed with the constants (and the amplitude) left at their classic values; all other random choices identical
 jit_classic INDEX 0..239 = (law, lvl, seed) of the classic suite, constants jittered as in rand_classic (same constants at both noise levels)
 inner_classic INDEX 0..77 = (law, lvl, seed) of the 13 laws with a constant that a + b root cannot absorb: EVERY inner constant times exp(U(-.7, .7)), also the small ints that bench_rand.jitter skips (Monod K, Hill K, Haldane Ki, ...)
 new_forms INDEX 0..209 = (form, lvl, seed): new_forms.NEW under the classic conditions
 fair_term INDEX 0..119 = (law, seed): law + b x1 with sd(b x1) = sd(law) over the box, noise sd = 5% of the LAW's own rms (same x and noise draws as the classic suite, whose rows are the "without the term" arm)
 one_* INDEX 0..39 = law; classic data (original constants, 5% noise, seed 0, N = 300) with one condition changed"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"  # before numpy
import sys, itertools, numpy as np
import bench_rand as BR, bench_classic as BC
from bench_unified import fit, check, key, emit
GRID = list(itertools.product(BC.T, BC.LVL, (0, 1, 2)))
e_ = np.exp; INNER = {  # name prefix -> (f(columns, constants), classic constants)
    "Michaelis": (lambda X, k: 2 * X[0] / (k[0] + X[0]), [.5]), "Monod": (lambda X, k: .8 * X[0] / (k[0] + X[0]), [2]), "Hill n=2": (lambda X, k: 1.5 * X[0] ** 2 / (k[0] ** 2 + X[0] ** 2), [1]), "Hill n=3": (lambda X, k: X[0] ** 3 / (k[0] ** 3 + X[0] ** 3), [1.2]),
    "logistic": (lambda X, k: 10 / (1 + k[0] * e_(-k[1] * X[0])), [9, .8]), "Gompertz": (lambda X, k: 5 * e_(-k[0] * e_(-k[1] * X[0])), [3, .5]), "Haldane": (lambda X, k: 2 * X[0] / (k[0] + X[0] + X[0] ** 2 / k[1]), [.5, 3]), "competitive": (lambda X, k: 2 * X[0] / (k[0] * (1 + X[1] / k[1]) + X[0]), [.5, .3]),
    "oscillator": (lambda X, k: X[0] * np.cos(k[0] * X[1]), [1.5]), "damped": (lambda X, k: e_(-k[0] * X[0]) * np.cos(k[1] * X[0]), [.3, 2]), "Bateman": (lambda X, k: 5 * (e_(-k[0] * X[0]) - e_(-k[1] * X[0])), [.2, 1.5]), "allometric": (lambda X, k: 3.4 * X[0] ** k[0], [.75]), "Arrhenius": (lambda X, k: 5 * e_(-k[0] / X[0]), [4])}
IGRID = [(next(n for n in BC.T if n.startswith(k)), k, l, s) for k in INNER for l in BC.LVL for s in (0, 1, 2)]
def box_data(f, box, sd_of, n=300, seed=0):
    rng = np.random.default_rng(seed); lo, hi = np.array(box, float).T; X = rng.uniform(lo, hi, (n, len(box))); fx = f(X); e = rng.standard_normal(n); sd = sd_of(fx)
    Xt = np.random.default_rng(seed + 1000).uniform(lo, hi, (2000, len(box))); return X, fx + sd * e, Xt, f(Xt)
RMS = lambda l: lambda f: l * np.sqrt(np.mean(f ** 2))
def cell(c, i):
    if c == "orig_rand":
        jit = BR.jitter; BR.jitter = lambda f, rng: (jit(f, rng), f)[1]; D = BR.rand_classic(i); m = D["meta"]
        return D["X"], D["y"], D["Xt"], D["ft"], BR.FIT[m["noise_family"]], dict(m, truth=D["truth"], terms=D["terms"], law=D["terms"][0]), i
    if c == "jit_classic":
        name, lvl, seed = GRID[i]; g = BR.jitter(BC.T[name][1], np.random.default_rng([seed, i // 6, 77])); f = lambda X: g(*X.T); d = len(BC.T[name][2])
        return *box_data(f, BC.T[name][2], RMS(lvl), seed=seed), "normal", dict(law=name, lvl=lvl, seed=seed, p=d, N=300, terms=[name]), seed
    if c == "classic": name, lvl, seed = GRID[i]; return *BC.data(name, lvl, seed), "normal", dict(law=name, lvl=lvl, seed=seed, p=len(BC.T[name][2]), N=300, terms=[name]), seed  # the suite itself, for the baselines
    if c == "new_forms":
        import new_forms as NF; name, lvl, seed = list(itertools.product(NF.NEW, BC.LVL, (0, 1, 2)))[i]; f, box, _ = NF.NEW[name]
        return *box_data(lambda X: f(*X.T), box, RMS(lvl), seed=seed), "normal", dict(law=name, lvl=lvl, seed=seed, p=len(box), N=300, terms=[name]), seed
    if c == "fair_term":
        name, seed = list(itertools.product(BC.T, (0, 1, 2)))[i]; _, f, box = BC.T[name]; lo, hi = np.array(box, float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(box))); b = f(*Z.T).std() / Z[:, 0].std()
        X, y, Xt, ft = BC.data(name, .05, seed); return X, y + b * X[:, 0], Xt, ft + b * Xt[:, 0], "normal", dict(law=name, lvl=.05, seed=seed, p=len(box), N=300, terms=[name, "x1"], b=b), seed
    if c == "inner_classic":
        name, k, lvl, seed = IGRID[i]; h, c0 = INNER[k]; box = BC.T[name][2]; assert np.allclose(h(np.array(box, float)[:, 1:], c0), BC.T[name][1](*np.array(box, float)[:, 1:]))
        cs = np.array(c0) * np.exp(np.random.default_rng([seed, i // 6, 78]).uniform(-.7, .7, len(c0))); return *box_data(lambda X: h(X.T, cs), box, RMS(lvl), seed=seed), "normal", dict(law=name, lvl=lvl, seed=seed, p=len(box), N=300, terms=[name], constants=cs.round(3).tolist()), seed
    name = list(BC.T)[i]; _, f0, box = BC.T[name]; d = len(box); f = lambda X: f0(*X[:, :d].T); kw, sd, terms = {}, RMS(.05), [name]
    if c in ("one_lognormal", "one_poisson"):  # y = f exp(.05 e) | Poisson, f scaled so that its rms noise is about 5% (mean 400); laws with f <= 0 somewhere are not run
        X, _, Xt, ft = BC.data(name, .05, 0); g = np.random.default_rng([0, i, 91]); fx = f(X); k = 400 / fx.mean() if c == "one_poisson" else 1; assert min(fx.min(), ft.min()) > 0, name
        return X, g.poisson(k * fx).astype(float) if k != 1 else fx * np.exp(.05 * g.standard_normal(300)), Xt, k * ft, c[4:], dict(law=name, N=300, p=d, terms=terms), 0
    if c == "one_N50": kw = dict(n=50)
    if c == "one_pad7": box = box + [(BR.LO, BR.HI)] * 7
    if c == "one_term": f = lambda X: f0(*X.T) + 1.5 * X[:, 0]; terms.append("x1")  # one more linear term, coefficient 1.5
    if c.startswith("one_snr"): sd = lambda fx: np.std(fx) / float(c[7:])
    assert c in ("one_N50", "one_pad7", "one_term", "one_snr2", "one_snr5", "one_snr10", "one_snr50"), c
    return *box_data(f, box, sd, **kw), "normal", dict(law=name, N=kw.get("n", 300), p=len(box), terms=terms), 0
if __name__ == "__main__":
    c, i = sys.argv[1], int(sys.argv[2]); X, y, Xt, ft, noise, meta, seed = cell(c, i); g, d = fit(X, y, noise, seed=seed); out = dict(meta, cell=c, index=i, fit_noise=noise, rule_noise=d["noise"])
    for pre, r in (("", g), ("rule_", d)):
        ok, info = check(r, Xt, ft, 1e-6); st = r["st"]; out |= {pre + k: v for k, v in dict(strict=ok, numeric=bool(info and info["maxerr"] < .01), key=key(st), K=len(st.trees), lp=round(st.lp, 2), secs=round(r["secs"], 1)).items()}
    emit(out)
