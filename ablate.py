"""Ablation driver for graph_eml (not edited): moves, budget, prior variants, funnel widths.
usage: python ablate.py GROUP [procs] >> results/ablate_GROUP.jsonl   (GROUP in moves budget prior widths); python ablate.py plot"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np
from math import log
from scipy.special import logsumexp
from multiprocessing import Pool
import graph_eml as G, bench_unified as B, bench_classic as BC

CLASSIC = ["relativistic m0/sqrt(1-v^2/c^2)", "Planck nu^3/(exp(nu/T) - 1)", "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)", "Bateman 5(exp(-0.2 t) - exp(-1.5 t))",
           "gravity G m1 m2/r^2", "Michaelis-Menten 2 S/(0.5 + S)", "Arrhenius 5 exp(-4/T)", "ideal gas n R T/V", "pendulum 2pi sqrt(L/g)",
           "kinetic m v^2/2", "logistic 10/(1 + 9 exp(-0.8 t))", "damped exp(-0.3 t) cos(2 t)"]
SANITY = [("lin", 3, False), ("lin", 5, True), ("allometric", 1, None), ("powlaw2", 2, None)]
SEEDS = (0, 1, 2)
D = dict(mv=G.MOVES, sweeps=40, chains=3, widths=(6, 3), kmax=4, scale=1., ratcode=False, fbits=.5, freed=True, atoms=True)  # the current default
ALLM = G.MOVES
CFG = {"moves": {"all": {}, "gibbs only": dict(mv=dict(gibbs=1.)), **{f"-{m}": dict(mv={k: v for k, v in ALLM.items() if k != m}) for m in ALLM}},
       "budget": {f"s{s}xc{c}": dict(sweeps=s, chains=c) for s in (20, 40, 80) for c in (1, 3, 6)},
       "prior": {"structure bits x0.5": dict(scale=.5), "structure bits x2": dict(scale=2.), "kmax 2": dict(kmax=2), "kmax 6": dict(kmax=6),
                 "float leaf log2 N": dict(fbits=1.), "no floats (rationals only)": dict(freed=False), "rational code length": dict(ratcode=True),
                 "rational code, no floats": dict(ratcode=True, freed=False)},
       "atoms": {**{f"atoms off {m}x": dict(atoms=False, sweeps=40 * m) for m in (1, 2, 4)}, "atoms on 4x": dict(sweeps=160)},
       "widths": {"(6,3)": dict(widths=(6, 3)), "(12,4)": dict(widths=(12, 4)), "(24,8,3)": dict(widths=(24, 8, 3))}}
O = (G.OPB.copy(), G.UNB.copy())

class GP(G.Graph):  # rational code length for the constant leaves: 1 + 2 log2(|num| + 1) + 2 log2(den)
    RAT = None
    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        if GP.RAT is None: return
        from fractions import Fraction
        old = 1 + np.log2(s.nc + s.p); new = np.array([1 + 2 * np.log2(f.numerator + 1) + 2 * np.log2(f.denominator) for f in (Fraction(c).limit_denominator(10) for c in G.CONSTS)])
        for l in range(s.nl):
            src, u, lp, ix = s.alts[l]; lp = lp.copy(); m = src < s.nc; lp[m] -= log(2) * (new[src[m]] - old); s.alts[l] = (src, u, lp - logsumexp(lp), ix)
        s.lpp = np.array([s.lps(s.nl, (v, 0)) for v in s.pool]); s.refresh()

def apply(c):
    sc = c["scale"]; G.OPB, G.UNB = O[0] * sc, O[1] * sc; G.LPO = -G.LN2 * G.OPB - logsumexp(-G.LN2 * G.OPB); GP.RAT = True if c["ratcode"] else None; G.Graph = GP

def fit2(X, y, at, c, seed):  # bench_unified.fit with the float-constant cost and the rationals-only switch exposed
    t0 = time.time(); fams = ("gaussian", "lognormal") if y.min() > 0 else ("gaussian",); runs = {}
    for fam in fams:
        out, tr = G.run(X, y, c["sweeps"], c["chains"], widths=c["widths"], kmax=c["kmax"], atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam, mv=c["mv"], seed=seed)
        runs[fam] = (out, logsumexp([d["lm"] for d in out.values()]))
    fam = max(runs, key=lambda f: runs[f][1]); out = runs[fam][0]; g = G.Graph(X, y, widths=c["widths"], kmax=c["kmax"], atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam)
    best = {}
    for d in sorted(out.values(), key=lambda d: -d["lm"]):
        if d["key"] not in best and len(best) < 6: best[d["key"]] = d
    z = np.log(y) if fam == "lognormal" else y; cand = []
    for k, d in best.items():
        F, th0, cs, la = B.evaluator(g, d["state"], at); g.set(d["state"]); prior = d["lm"] - g.LL; cand.append((d["lm"], k, d, th0, False))
        if len(th0) and c["freed"]:
            th, co, mu = B.lsfit(F, X, z, th0)
            if mu is not None and np.isfinite(mu).all(): cand.append((g.lev(g.yy - np.sum((z - mu) ** 2), len(d["state"][2])) + prior - len(th0) * c["fbits"] * np.log(len(y)), k, d, th, True))
    sc, k, d, th, freed = max(cand, key=lambda t: t[0]); lm = np.array([e["lm"] for e in out.values()])
    return dict(fam=fam, key=k, freed=freed, state=d["state"], th=np.asarray(th), g=g, at=at, secs=time.time() - t0)

def sanity(kind, p, dense, seed):
    rng = np.random.default_rng([seed, p, int(bool(dense)), len(kind)])
    if kind == "lin":
        X = rng.standard_normal((200, p)); beta = np.where(np.arange(p) < (p if dense else min(3, p)), rng.choice([-1, 1], p) * rng.uniform(.5, 2, p), 0)
        y = 1 + X @ beta + rng.standard_normal(200); true = {f"x{j + 1}" for j in np.flatnonzero(beta)}
    else:
        X = rng.uniform(.5, 50, (200, 1)) if p == 1 else rng.uniform(.5, 5, (200, 2)); a = [.75] if p == 1 else [1.5, -.5]
        y = 3.4 * np.prod(X ** a, 1) * np.exp(.05 * rng.standard_normal(200)); true = {f"ln(x{j + 1})" for j in range(p)}
    return X, y, true

def atoms(tag, X, y, **kw):  # library build is config independent: cache on disk
    if not ATOMS_ON[0]: return dict(A=None, bits=(), names=(), spec=[], secs=0.)
    import pickle; os.makedirs("/tmp/ablate_cache", exist_ok=True); fn = f"/tmp/ablate_cache/{abs(hash(tag)) % 10**12}.pkl"
    if os.path.exists(fn): return pickle.load(open(fn, "rb"))
    at = B.atoms(X, y, **kw); pickle.dump(at, open(fn, "wb")); return at

ATOMS_ON = [True]
def job(a):
    grp, name, target, seed = a; c = dict(D, **CFG[grp][name]); apply(c); ATOMS_ON[0] = c["atoms"]; t = time.time()
    if isinstance(target, str):
        X, y, Xg, fg = BC.data(target, .01, seed); at = atoms(('c', target, seed), X, y); r = fit2(X, y, at, c, seed); ok = B.check(r, Xg, fg, 1e-6)[0]; kind = "classic"
    else:
        X, y, true = sanity(*target, seed); at = atoms(('s', target, seed), X, y) if X.shape[1] <= 2 else atoms(('s', target, seed), X, y, pmax=0)
        r = fit2(X, y, at, dict(c, kmax=max(c["kmax"], X.shape[1] + 2)), seed); ok = set(r["key"].split(" + ")) == true; kind = "sanity"
    return dict(group=grp, config=name, kind=kind, target=str(target), seed=seed, recovered=bool(ok), key=r["key"], fam=r["fam"], secs=round(time.time() - t, 1))

def main(grp, procs):
    jobs = [(grp, n, t, s) for n in CFG[grp] for t in CLASSIC + SANITY for s in SEEDS]
    with Pool(procs) as P:
        for row in P.imap_unordered(job, jobs, chunksize=1): print(json.dumps(row), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "test": print(job(("moves", "all", CLASSIC[5], 0)), job(("moves", "all", SANITY[0], 0)))
    elif sys.argv[1] in CFG: main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)

def table():  # recovery / wall time per config, split classic vs sanity
    import glob, collections
    R = [json.loads(l) for f in sorted(glob.glob("results/ablate_*.jsonl")) for l in open(f)]; S = collections.defaultdict(list)
    for r in R: S[(r["group"], r["config"])].append(r)
    rows = []
    for (g, c), v in S.items():
        cl, sa = [r for r in v if r["kind"] == "classic"], [r for r in v if r["kind"] == "sanity"]
        rows.append((g, c, len(cl), np.mean([r["recovered"] for r in cl]) if cl else np.nan, len(sa), np.mean([r["recovered"] for r in sa]) if sa else np.nan, np.mean([r["secs"] for r in v])))
    return rows

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = table(); fig, ax = plt.subplots(figsize=(8, .3 * len(rows) + 1.5)); y = np.arange(len(rows))[::-1]
    ax.barh(y + .2, [r[3] for r in rows], .4, label="classic recovery"); ax.barh(y - .2, [r[5] for r in rows], .4, label="sanity exact")
    ax.set_yticks(y, [f"{r[0]}: {r[1]} ({r[6]:.0f}s)" for r in rows]); ax.legend(); ax.set_xlim(0, 1); plt.tight_layout(); plt.savefig("figures/ablation.png", dpi=130)

if __name__ == "__main__" and sys.argv[1] in ("table", "plot"):
    if sys.argv[1] == "plot": plot()
    for r in table(): print("| " + " | ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r) + " |")
