"""Why arm G of gate_ab.py is worse on 12 Poisson-scored draws.  usage: WT=dir python diag_nb.py refit | score  (no model code changes; WT as in gate_ab.redo)
refit: the two arms (with the deadline fix) again on the 12 draws, same budget rule, full trees and constants kept (the gate rows cut keys at 400 characters). -> results/diag_nb_fits.pkl
score: truth structure fitted, lp of truth / base / G, dispersion, where the gain and the error come from, ranking with a quasi-Poisson phi. -> results/diag_nb.jsonl"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, pickle, inspect, subprocess, tempfile, numpy as np
from multiprocessing.pool import ThreadPool
import grid_v2new as V
SEEDS = [3006, 3033, 3039, 3042, 3046, 3049, 3052, 3056, 3061, 3078, 3097, 3114]
ROOT, W = V.ROOT, os.environ["WT"]

def one(arm, seed, B, out):
    sys.path[0] = arm; import bench_unified as U, bench_rand as BR; assert U.__file__.startswith(arm + "/")
    D = BR.sim_rand(seed); _, d = U.fit(D["X"], D["y"], BR.FIT[D["meta"]["noise_family"]], seed=seed, budget=B, max_gb=3); st = d["st"]; assert d["noise"] == "poisson"
    pickle.dump(dict(top=st.top, trees=st.trees, v=st.v, lp=st.lp), open(out, "wb"))

def refit():
    with ThreadPool(4) as P:
        F = V.cal(P); print("host factor", round(F, 3), flush=True)
        def go(j):
            s, a = j; out = f"{tempfile.gettempdir()}/diag_nb_{s}_{a}.pkl"
            subprocess.run([sys.executable, os.path.abspath(__file__), "one", f"{W}/{a}_fix", str(s), str(.92 * 120 * F), out], cwd=f"{W}/{a}_fix", check=True)
            print(s, a, flush=True); return (s, a), pickle.load(open(out, "rb")) | dict(F=F)
        R = dict(P.map(go, [(s, a) for s in SEEDS for a in ("base", "G")], chunksize=1))
    pickle.dump(R, open(f"{ROOT}/results/diag_nb_fits.pkl", "wb")); print("ALL DONE")

def score():
    sys.path.insert(0, f"{W}/base_fix"); import infer, bench_unified as U, bench_rand as BR, rand_diag as RD
    assert infer.__file__.startswith(W)
    src = inspect.getsource(BR.draw); assert src.count("return dict(X=X,") == 1; ns = dict(vars(BR)); exec(src.replace("return dict(X=X,", "return dict(f=f, X=X,"), ns)
    fits = pickle.load(open(f"{ROOT}/results/diag_nb_fits.pkl", "rb")); out = open(f"{ROOT}/results/diag_nb.jsonl", "w"); np.seterr(all="ignore")
    for s in SEEDS:
        D = ns["draw"](s); X, y, f = D["X"], D["y"], D["f"]; m = infer.Model(X, y, "poisson"); m.Pf = X[:48]; M2 = infer.Model(D["Xt"], D["ft"], "poisson"); med = np.median(y); nf = D["meta"]["noise_family"]; N = len(y)
        best = None
        for t, R in RD.truths(D["terms"], D["meta"]["fam"]):
            R = tuple(sorted(map(RD.G.canon, R), key=repr)); er, v, _ = RD.exact(M2, t, R)
            if er > 1e-6: continue
            st = m.score(t, R); lv, v2, _ = m.fit(t, R, v[1 + len(R):])
            for c in ((st.lp, t, R, st.v), (lv + m.lprior(t, R), t, R, v2)):
                if c[3] is not None and np.isfinite(c[0]) and (best is None or c[0] > best[0]): best = c
        A = {a: (fits[s, a]["lp"], fits[s, a]["top"], fits[s, a]["trees"], fits[s, a]["v"]) for a in ("base", "G")} | ({"truth": best} if best else {})
        C = {}
        for a, (lp, top, trees, v) in A.items():
            K = len(trees); pr = lambda Z: np.exp(m.design(trees, v[1 + K:], Z) @ v[:1 + K]) if top else m.design(trees, v[1 + K:], Z) @ v[:1 + K]
            mu = pr(X); rr = m.res(top, m.design(trees, v[1 + K:]) @ v[:1 + K]); dev = rr ** 2; d = K + len(v) - 1 - K
            assert abs(m.lev(dev.sum(), d) + m.lprior(top, trees) - lp) < 1e-3 * max(1, abs(lp)) * 1e-2 + .05, (s, a, m.lev(dev.sum(), d) + m.lprior(top, trees), lp)
            C[a] = dict(lp=float(lp), D=float(dev.sum()), pen=float(m.lev(0, d) - m.c0 + m.lprior(top, trees)), d=d, K=K, top=int(top), dev=dev, mu=mu, pearson=float(np.sum((y - mu) ** 2 / np.maximum(mu, 1e-9)) / max(N - d - 1, 1)))
            for n, Z, ft in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
                p = pr(Z); fin = np.isfinite(p); e2 = np.where(fin, (p - ft) ** 2, np.inf); o = np.sort(e2)[::-1]
                C[a] |= {"ratio_" + n: float(e2.mean() / ((med - ft) ** 2).mean()), "worst1pct_" + n: float(o[:20].sum() / o.sum()) if np.isfinite(o.sum()) else 1., "nonfinite_" + n: int((~fin).sum()),
                         "pmax_" + n: float(np.nanmax(p) / ft.max()), "outside_" + n: float(np.mean((p > ft.max()) | (p < ft.min()))), "medrel_" + n: float(np.median(np.abs(p - ft)) / np.median(np.abs(med - ft)))}
        phi = C[min(C, key=lambda a: C[a]["D"])]["pearson"]; phi0 = float(np.mean((y - f) ** 2 / f))
        for c in C.values(): c["q"] = -c["D"] / (2 * phi) + c["pen"]; c["q0"] = -c["D"] / (2 * phi0) + c["pen"]
        gain = C["base"]["dev"] - C["G"]["dev"]; top5 = y >= np.quantile(y, .95); o = np.sort(gain)[::-1]
        row = dict(seed=s, family=nf, fam=D["meta"]["fam"], p=D["meta"]["p"], N=N, snr=D["meta"]["snr"], mean_f=float(f.mean()), phi_true=phi0, phi_theory=float(1 + np.mean(f ** 2) / np.mean(f) / int(nf[2:])), phi_fit=phi, ymax_over_fmax=float(y.max() / f.max()),
                   dlp_G_base=C["G"]["lp"] - C["base"]["lp"], gain_from_top5pct_y=float(gain[top5].sum() / gain.sum()) if gain.sum() > 0 else None, gain_top1pct_points=float(o[:max(1, N // 100)].sum() / gain.sum()) if gain.sum() > 0 else None,
                   **{a: {k: v for k, v in c.items() if k not in ("dev", "mu")} for a, c in C.items()})
        out.write(json.dumps(row) + "\n"); out.flush()
        r = lambda k: " ".join(f"{a} {C[a][k]:.4g}" for a in C)
        print(f"{s} {nf} phi true {phi0:.1f} fit {phi:.1f} | lp {r('lp')} | q {r('q')} | q0 {r('q0')} | ratio_in {r('ratio_in')} | medrel_in {r('medrel_in')} | worst1% {r('worst1pct_in')} | pmax {r('pmax_in')} | top5y {row['gain_from_top5pct_y']}", flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    else: globals()[sys.argv[1]]()
