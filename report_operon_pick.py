"""Operon 120 s grid rows with p >= 50 and N <= 200: pyoperon's default pick (MDL at noise sd 1) v BIC v the fair pick (operon_pick: MDL at the sd of the best front member), from the stored fronts, no new runs.
usage: python report_operon_pick.py > notes/operon_pick_p50.md.  ratio = that sd estimate / true rms noise sd."""
import json, subprocess, numpy as np, sympy as sp, rand_base as RB, bench_rand as BR, bench_linreg as BL, bench_wide as BW, bench_classic as BC
FILES = dict(wide="grid-v2-wide", linreg="grid-v2-wide", random="grid-operon-gplearn", fair_term="grid-operon-gplearn")

def rows(suite):
    ref = f"origin/{FILES[suite]}"; return ref, [json.loads(l) for l in subprocess.check_output(["git", "show", f"{ref}:results/grid_operon_{suite}.jsonl"], text=True).splitlines()]

def true_sd(D):  # rms of the noise sd given f (bench_rand.draw), f taken on the 2000 test rows
    f, nf = D["ft"], D["meta"]["noise_family"]; rms = lambda v: np.sqrt(np.mean(v ** 2))
    if nf == "poisson": return np.sqrt(f.mean())
    if nf == "gamma5": return np.sqrt(np.mean(f ** 2) / 5)
    if nf in ("nb2", "nb10"): return np.sqrt(np.mean(f + f ** 2 / int(nf[2:])))
    sd = f.std() / D["meta"]["snr"]
    if nf == "lognormal": v = (f.std() / f.mean() / D["meta"]["snr"]) ** 2; return rms(f) * np.sqrt(np.exp(v) * (np.exp(v) - 1))
    if nf == "hetero1": return sd * rms(1 + np.abs(f)) / np.mean(1 + np.abs(f))
    if nf == "hetero|f|": return sd * rms(f) / np.mean(np.abs(f))
    assert nf in ("normal", "t3"), nf; return sd

def problem(suite, r):  # -> X, y, true noise sd
    if suite == "linreg":
        X, y, _, _, beta, gamma = BL.sim(seed=int(r["seed"]), **BL.REGIMES[r["case"]]); f = 1 + X @ beta + (0 if gamma is None else gamma[2] * X[:, gamma[0]] * X[:, gamma[1]]); return X, y, f.std() / BL.SNR
    D = (BR.sim_rand if r["case"] == "rand_rand" else BR.rand_classic)(int(r["seed"])); return D["X"], D["y"], true_sd(D)

def picks(suite, r):  # -> {pick: (index in the front, exact)}
    F = r["front"]; d = min(range(len(F)), key=lambda k: F[k]["mdl"]); b = min(range(len(F)), key=lambda k: F[k]["bic"])
    if suite == "linreg": assert F[r["pick"]]["exact"] == r["exact"]; return dict(default=(d, F[d]["exact"]), bic=(b, F[b]["exact"]), fair=(r["pick"], r["exact"]))
    assert (d, b) == (r["pick_sd1"], r["pick_bic"]); return {k: (r["pick" + s], str(r["exact" + s]) == "True") for k, s in (("default", "_sd1"), ("bic", "_bic"), ("fair", ""))}

def check_data(X, y, r, k):  # the stored formula reproduces its stored mse on the rebuilt data
    xs = RB.SYM(X.shape[1]); m = r["front"][k]; e = sp.sympify(m["expr"], locals={f"X{j + 1}": s for j, s in enumerate(xs)}); np.seterr(all="ignore")
    mse = np.mean((np.asarray(sp.lambdify(xs, e, "numpy")(*X.T), float) - y) ** 2); assert abs(mse - m["mse"]) < 2e-2 * m["mse"] + 1e-6 * y.var(), (r["case"], r["seed"], mse, m["mse"])

def size(suite, r):
    if suite == "wide": n, z = r["case"].split("|"); return len(BW.T[n][1]), BW.N
    if suite == "fair_term": return len(BC.T[r["case"].split("|")[0]][2]), BC.N
    if suite == "linreg": R = BL.REGIMES[r["case"]]; return R["p"], R.get("N", 2000)
    D = (BR.sim_rand if r["case"] == "rand_rand" else BR.rand_classic)(int(r["seed"])); return D["X"].shape[1], len(D["y"])

out, lines = {}, []
for suite in FILES:
    ref, R = rows(suite); S = [r for r in R if size(suite, r)[0] >= 50 and size(suite, r)[1] <= 200]; commit = subprocess.check_output(["git", "rev-parse", "--short", ref], text=True).strip()
    if not S: lines.append(f"| {suite} | {len(R)} | 0 | - | - | - | - | - | - | - | {commit} |"); continue
    P, q = [], []
    for r in S:
        X, y, s = problem(suite, r); p = picks(suite, r); check_data(X, y, r, p["fair"][0]); P.append(p); q.append(float(r["sd"]) / s)
    n = lambda k: sum(bool(p[k][1]) for p in P)
    lines.append(f"| {suite} | {len(R)} | {len(S)} | {n('default')} | {n('bic')} | {n('fair')} | {sum(p['default'][1] and not p['fair'][1] for p in P)} | {sum(p['fair'][1] and not p['default'][1] for p in P)} | {np.median(q):.3g} ({min(q):.3g} to {max(q):.3g}) | {sum(v < .8 for v in q)} | {commit} |")
print("Operon, 120 s grid, rows with p >= 50 and N <= 200. Right = exact under each suite's own rule (linreg: the true inputs and nothing else). From stored fronts, no new runs (report_operon_pick.py).\n")
print("| suite | rows | p >= 50, N <= 200 | right: default | right: BIC | right: fair | default only | fair only | sd estimate / true sd: median (range) | ratio < 0.8 | source commit |\n|" + "---|" * 11); print("\n".join(lines))
