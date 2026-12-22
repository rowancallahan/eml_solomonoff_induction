"""Predictions from the full posterior against the MAP, one run. usage: python pavg.py SUITE CASE SEED   (random: CASE = rand_rand | rand_classic)
Needs on the path, after this branch: grid_mae.py and its suite files (branch grid-mae). Error = MAE against the noise-free truth / MAE of median(y_train), as notes/grid_mae.md."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np, bench_unified as U, bench_rand as BR, grid_mae as GM
def noisy(seed):  # held-out noisy y at Xt for a random draw: the generator's own noise law, a separate stream (the training y is unchanged)
    D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); nf, snr = D["meta"]["noise_family"], D["meta"]["snr"]; r = np.random.default_rng([seed, 32]); ft = D["ft"]; e = r.standard_normal(len(ft))
    f = ft; sd = np.std(f) / snr if nf != "gamma5" else None  # scales from the in-range truth (2000 points of the same box as the training inputs)
    yt = {"normal": lambda: ft + sd * e, "hetero1": lambda: ft + sd * (1 + np.abs(ft)) / np.mean(1 + np.abs(f)) * e, "hetero|f|": lambda: ft + sd * np.abs(ft) / np.mean(np.abs(f)) * e, "t3": lambda: ft + sd / np.sqrt(3) * r.standard_t(3, len(ft)),
          "lognormal": lambda: ft * np.exp(np.std(f) / f.mean() / snr * e), "gamma5": lambda: r.gamma(5, ft / 5), "poisson": lambda: r.poisson(ft).astype(float), "nb2": lambda: r.negative_binomial(2, 2 / (2 + ft)).astype(float), "nb10": lambda: r.negative_binomial(10, 10 / (10 + ft)).astype(float)}[nf]()
    return D, yt
suite, case, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); assert seed < 900_000; t = time.time(); X, y, pts = GM.data(suite, case, seed); out = dict(suite=suite, case=case, seed=seed, N=len(y), p=X.shape[1]); yt = None
if suite == "random": D, yt = noisy(seed); fam = D["meta"]["noise_family"]; noise = BR.FIT[fam]; out |= dict(noise_family=fam, covered=fam in ("normal", "lognormal", "poisson"), fam=D["meta"]["fam"])
else: noise = "normal"; out |= dict(noise_family="normal", covered=True)
r = U.fit(X, y, noise, seed=seed)[1] if suite != "linreg" else U.fit1(X, y, noise, seed=seed); st = r["st"]; med = np.median(y)  # the domain rule's family; the posterior is over that family's states only
out |= dict(fit_noise=r["noise"], key=U.key(st)[:300], mass=round(r["mass"], 4), n_scored=r["n_scored"])
for col, (Z, f) in zip(("in", "ex"), pts):
    mu, md, lo, hi, n = U.post(r, Z); base = np.abs(f - med).mean()
    for arm, p in (("map", U.pred(st, Z)), ("mean", mu), ("median", md)): e = np.abs(p - f).mean() / base; out[f"{arm}_{col}"] = float(e) if np.isfinite(e) else None
    out[f"n_states_{col}"] = n
    if col == "in" and yt is not None: out["cover90"] = float(np.mean((yt >= lo) & (yt <= hi))); out["width90"] = float(np.median(hi - lo) / np.std(yt))
print(json.dumps(out | dict(secs=round(time.time() - t, 1))))
