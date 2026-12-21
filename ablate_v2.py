"""Core ablation on graph v2 (code from a worktree of origin/graph-v2, not edited). V2DIR=/tmp/v2 python ablate_v2.py GROUP [procs] >> results/ablate_v2_GROUP.jsonl
GROUP in moves budget; python ablate_v2.py table"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path.insert(0, os.environ.get("V2DIR", "/tmp/v2"))
import json, time, glob, collections, numpy as np
from multiprocessing import Pool
import graph_eml as G, bench_unified as B, bench_classic as BC
assert G.__file__.startswith(os.environ.get("V2DIR", "/tmp/v2")) and hasattr(G.Model, "informed")
CLASSIC = ["relativistic m0/sqrt(1-v^2/c^2)", "Planck nu^3/(exp(nu/T) - 1)", "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)", "Bateman 5(exp(-0.2 t) - exp(-1.5 t))",
           "gravity G m1 m2/r^2", "Michaelis-Menten 2 S/(0.5 + S)", "Arrhenius 5 exp(-4/T)", "ideal gas n R T/V", "pendulum 2pi sqrt(L/g)",
           "kinetic m v^2/2", "logistic 10/(1 + 9 exp(-0.8 t))", "damped exp(-0.3 t) cos(2 t)"]
SANITY = [("lin", 3, False), ("lin", 5, True), ("allometric", 1, None), ("powlaw2", 2, None)]
M = G.MOVES; drop = lambda *k: dict(mv={m: v for m, v in M.items() if m not in k})
CFG = {"moves": {"v2 default": {}, "library proposals off (-screen -indep)": drop("screen", "indep"), "no shallow library (leaves only)": dict(level=-1),
                 "radd off (-informed)": drop("informed"), "root add/delete off (-informed -block -screen -indep)": drop("informed", "block", "screen", "indep"),
                 "-block": drop("block"), "-edit": drop("edit"), "-wrap": drop("wrap")},
       "budget": {f"{m}x sweeps ({40 * m})": dict(sweeps=40 * m) for m in (1, 2, 4)}}

def sanity(kind, p, dense, seed):
    rng = np.random.default_rng([seed, p, int(bool(dense)), len(kind)])
    if kind == "lin":
        X = rng.standard_normal((200, p)); beta = np.where(np.arange(p) < (p if dense else min(3, p)), rng.choice([-1, 1], p) * rng.uniform(.5, 2, p), 0)
        y = 1 + X @ beta + rng.standard_normal(200); true = {f"x{j + 1}" for j in np.flatnonzero(beta)}
    else:
        X = rng.uniform(.5, 50, (200, 1)) if p == 1 else rng.uniform(.5, 5, (200, 2)); a = [.75] if p == 1 else [1.5, -.5]
        y = 3.4 * np.prod(X ** a, 1) * np.exp(.05 * rng.standard_normal(200)); true = {f"ln(x{j + 1})" for j in range(p)}
    return X, y, true

def job(a):
    grp, name, target, seed = a; kw = CFG[grp][name]; t = time.time()
    if isinstance(target, str):
        X, y, Xg, fg = BC.data(target, .01, seed); g, _ = B.fit(X, y, "normal", seed=seed, **kw); ok = B.check(g, Xg, fg, 1e-6)[0]; kind = "classic"
    else:
        X, y, true = sanity(*target, seed); g, _ = B.fit(X, y, "normal" if target[0] == "lin" else "lognormal", seed=seed, **kw)
        ok = {G.show(e) for e in g["st"].trees} == true and g["st"].top == (target[0] != "lin"); kind = "sanity"
    return dict(group=grp, config=name, kind=kind, target=str(target), seed=seed, recovered=bool(ok), key=B.key(g["st"]), secs=round(time.time() - t, 1))

def main(grp, procs):
    jobs = [(grp, n, t, s) for n in CFG[grp] for t in CLASSIC + SANITY for s in (0, 1, 2)]
    with Pool(procs) as P:
        for row in P.imap_unordered(job, jobs, chunksize=1): print(json.dumps(row), flush=True)

def table(pre="results/ablate_v2_"):
    R = [json.loads(l) for f in sorted(glob.glob(pre + "*.jsonl")) for l in open(f)]; S = collections.defaultdict(list)
    for r in R: S[(r["group"], r["config"])].append(r)
    for (g, c), v in S.items():
        cl, sa = [r for r in v if r["kind"] == "classic"], [r for r in v if r["kind"] == "sanity"]
        print(f"| {g} | {c} | {np.mean([r['recovered'] for r in cl]):.2f} ({len(cl)}) | {np.mean([r['recovered'] for r in sa]):.2f} ({len(sa)}) | {np.mean([r['secs'] for r in v]):.0f} |")

if __name__ == "__main__":
    if sys.argv[1] == "test": print(job(("moves", "v2 default", CLASSIC[5], 0)), job(("moves", "v2 default", SANITY[2], 0)))
    elif sys.argv[1] == "table": table()
    else: main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
