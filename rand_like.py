"""Like-for-like cells: classic laws, {original, jittered} constants x {classic suite, rand_classic} conditions, and one condition at a time.
usage: python rand_like.py CELL INDEX (one row on stdout).  Same v2 call (bench_unified.fit) and same criterion (bench_unified.check, 1e-6 on 2000 noiseless points of the box) in every cell.
 orig_rand  INDEX = seed 50000..50119: the rand_classic draw of that seed with the constants (and the amplitude) left at their classic values; all other random choices identical
 jit_classic INDEX 0..239 = (law, lvl, seed) of the classic suite, constants jittered as in rand_classic (same constants at both noise levels)
 one_* INDEX 0..39 = law; classic data (original constants, 5% noise, seed 0, N = 300) with one condition changed"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"  # before numpy
import sys, itertools, numpy as np
import bench_rand as BR, bench_classic as BC
from bench_unified import fit, check, key, emit
GRID = list(itertools.product(BC.T, BC.LVL, (0, 1, 2)))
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
    name = list(BC.T)[i]; _, f0, box = BC.T[name]; d = len(box); f = lambda X: f0(*X[:, :d].T); kw, sd, terms = {}, RMS(.05), [name]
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
