"""Structure-mass calibration with Rao-Blackwellised masses (rb.py) on the classic suite (calibration branch's setup: 1% / 5% noise x 3 seeds, generating noise).
usage: SHARD=k/n python calib_rb.py run > results/rb_classic.jsonl;   python calib_rb.py report
Per run, mass of the MAP structure family (snapped and free forms merged) by: cache (as fit1: exp(lp) normalised over every scored state), visit (cold-chain
frequency), rb (rb.py over the same chains; coordinates = MAP roots + the RTOP most visited roots + top), cache_rb (cache estimator after the RB pass scored the flip neighbours). Also the test error of the RB mixture mean vs the MAP plug-in."""
import sys, json, time, collections, numpy as np
from scipy.special import logsumexp
import graph_eml as G, bench_unified as U, bench_classic as BC, rb
RTOP, FAST0 = 20, G.fast
def keep(*a, **k): m, tr = FAST0(*a, **k); m.trace = tr; return m, tr  # fit1 drops the traces
G.fast = keep
fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))

def run():
    for name, lvl, seed in U.shard([(n, l, s) for s in (0, 1, 2) for n in BC.T for l in (.01, .05)]):
        X, y, Xg, fg = BC.data(name, lvl, seed); r = U.fit1(X, y, "normal", seed=seed); m, st = r["m"], r["st"]; ok, info = U.check(r, Xg, fg, 1e-6); tr = m.trace; burn = len(tr[0]) // 2
        S = [s for s in m.cache.values() if np.isfinite(s.lp)]; lz = logsumexp([s.lp for s in S]); F = fam(st)
        cnt = collections.Counter(e for t in tr for s in t[burn:] for e in s.trees); R = ["top"] + sorted(set(st.trees) | {e for e, _ in cnt.most_common(RTOP)}, key=repr)
        t0 = time.time(); M, I, V = rb.rb(m, tr, R, burn); t1 = time.time(); mu = rb.predictive(M, Xg); rmse = lambda f: float(np.sqrt(np.mean((f - fg) ** 2) / np.mean(fg ** 2)))
        U.emit(dict(target=name, lvl=lvl, seed=seed, recovered=ok, key=U.key(st), cache=float(np.exp(logsumexp([s.lp for s in S if fam(s) == F]) - lz)),
                    visit=sum(w for s, w in V.items() if fam(s) == F), cache_rb=float(np.exp(logsumexp([s.lp for s in m.cache.values() if fam(s) == F]) - logsumexp([s.lp for s in m.cache.values() if np.isfinite(s.lp)]))), rb=sum(w for s, w in M.items() if fam(s) == F), n_coords=len(R), sweeps=len(tr[0]),
                    test_rmse_map=rmse(U.pred(st, Xg)), test_rmse_rb=rmse(mu), secs=r["secs"], secs_rb=t1 - t0))

def report():
    R = [json.loads(l) for l in open("results/rb_classic.jsonl")]; y = np.array([r["recovered"] for r in R], float); E = [0, .2, .4, .6, .8, .95, 1.0001]
    print(f"runs {len(R)}, recovered {y.mean():.3f}, median s {np.median([r['secs'] for r in R]):.1f}, median RB s {np.median([r['secs_rb'] for r in R]):.2f}")
    print("| estimator | mean mass | Brier | ECE | seed-to-seed sd (median over target x noise) | bins (mean -> recovered (n)) |\n|---|---|---|---|---|---|")
    for k in ("cache", "cache_rb", "visit", "rb"):
        p = np.array([r[k] for r in R]); b = np.digitize(p, E) - 1; ece = sum((b == i).sum() * abs(p[b == i].mean() - y[b == i].mean()) for i in range(6) if (b == i).any()) / len(p)
        G_ = collections.defaultdict(list); [G_[(r["target"], r["lvl"])].append(r[k]) for r in R]; sd = np.median([np.std(v, ddof=1) for v in G_.values() if len(v) > 1])
        print(f"| {k} | {p.mean():.3f} | {np.mean((p - y) ** 2):.3f} | {ece:.3f} | {sd:.3f} | " + ", ".join(f"{p[b == i].mean():.2f}->{y[b == i].mean():.2f} ({(b == i).sum()})" for i in range(6) if (b == i).any()) + " |")
    a, b = np.array([r["test_rmse_map"] for r in R]), np.array([r["test_rmse_rb"] for r in R]); print(f"test rel. RMSE: MAP median {np.median(a):.2e}, RB mixture median {np.nanmedian(b):.2e}, RB better in {np.mean(b < a):.2f} of runs ({np.isnan(b).sum()} runs nan: a state infinite on the test grid)")

if __name__ == "__main__": run() if sys.argv[1] == "run" else report()
