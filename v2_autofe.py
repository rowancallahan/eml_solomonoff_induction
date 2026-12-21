"""Harness: graph-v2 (graph_eml.py via bench_unified.py) on the autofe simulator (bench_autofe.sim), same grid as bench_autofe.py.
usage: V2_DIR=<checkout of graph-v2 at the stable commit> [SHARD=k/n] python v2_autofe.py run [TRUTH ...] > results/v2_autofe800.jsonl
       python v2_autofe.py table results/v2_autofe800.jsonl
Row = bench_autofe.run's row with the `v2` method: exact = MAP structure refits the noiseless test mean (bench_unified.check, tol 1e-6 / 1e-3 for noisy
families), r2 = held-out R^2 vs the noiseless mean, key / equation / mass / lp / secs from bench_unified. No try/except: a crash aborts the shard."""
import os, sys, json, itertools, importlib.util, numpy as np
V2 = os.environ["V2_DIR"]; assert os.path.exists(f"{V2}/bench_unified.py"), V2
spec = importlib.util.spec_from_file_location("bench_autofe_mine", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_autofe.py")); BA = importlib.util.module_from_spec(spec); spec.loader.exec_module(BA)
sys.path.insert(0, V2); import bench_unified as U, graph_eml as G  # V2 has its own (older) bench_autofe.py: never import that name
def one(truth, p, N, snr, seed):
    X, y, Xt, ft, yt, fam, true = BA.sim(truth, p, N, snr, seed); noise = "poisson" if fam == "poisson" else "normal"
    g, d = U.fit(X, y, noise); ok, info = U.check(g, Xt, ft, 1e-6); st = g["st"]
    pr = U.pred(st, Xt); return dict(truth=truth, p=p, N=N, snr=snr, seed=seed, true={k: float(v) for k, v in true["coef"].items()},
        v2=dict(exact=bool(ok), r2=float(1 - np.mean((pr - ft) ** 2) / np.var(ft)), key=U.key(st), equation=U.equation(st, p), lp=round(st.lp, 2), K=len(st.trees), mass=round(g["mass"], 4),
                top=bool(st.top), noise=noise, secs=round(g["secs"], 1), n_scored=g["n_scored"], chains_agree=g["chains_agree"], refit_maxerr=info and info["maxerr"]))
def run(*truths):
    grid = list(itertools.product(truths or BA.TRUTHS, (5, 10), (200, 1000), (10, 2), range(10)))
    for t, p, N, snr, seed in U.shard(grid): U.emit(one(t, p, N, snr, seed))
def table(f):
    R = [json.loads(l) for l in open(f)]; print("| truth | v2 exact | v2 median R² | v2 median s | n |\n|---|---|---|---|---|")
    for t in BA.TRUTHS:
        g = [r for r in R if r["truth"] == t]
        if g: print(f"| {t} | {np.mean([r['v2']['exact'] for r in g]):.2f} | {np.median([r['v2']['r2'] for r in g]):.4f} | {np.median([r['v2']['secs'] for r in g]):.0f} | {len(g)} |")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
