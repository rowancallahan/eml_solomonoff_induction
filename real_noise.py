"""Shape of the noise on the real development sets, from stored fits, nothing refitted. usage: python real_noise.py -> results/real_noise.json and the table
Per set, held-out residuals of the five folds of our equation (log scale where its noise model is lognormal) and of boosting (own scale), each fold divided by its standard deviation: excess kurtosis (normal: 0); spread ratio = rms residual in the upper / lower third of the predictions (even variance: 1).
Nats per held-out row over a normal with constant variance, all fitted on the TRAINING residuals of our equation: t = Student t; uneven = normal with ln sd = a + b * (prediction, standardised); both = t with that sd."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, collections, numpy as np; sys.path.append("audit"); from scipy import stats; from scipy.optimize import minimize; from multiprocessing import get_context
def shape(P, r): lo, hi = np.quantile(P, [1 / 3, 2 / 3]); return float(stats.kurtosis(r)), float(np.sqrt(np.mean(r[P >= hi] ** 2) / np.mean(r[P <= lo] ** 2)))
def dens(tail, uneven):
    def nl(q, m, r): s = np.exp(np.clip(q[0] + uneven * q[1] * m, -30, 30)); return -(stats.t.logpdf(r / s, 2 + np.exp(np.clip(q[2], -5, 7))) if tail else stats.norm.logpdf(r / s)) + np.log(s)
    return nl
def job(a):
    n, new, R = a; np.seterr(all="ignore"); D = __import__("real_new" if new else "real_cv"); G = {r["split"]: r["out"]["gbm"]["pred"] for r in R if r["method"] == "gbm"}; A, B, P, Q, L, ln = [], [], [], [], collections.defaultdict(list), 0
    for r in (r for r in R if r["method"] == "ours"):
        X, y, Z, z = D.split(n, r["split"]); o = r["out"]["ours"]; f, p, g = (np.array(v, float) for v in (o["fit"], o["pred"], G[r["split"]])); l = o["noise"] == "lognormal"; ln += l; T = np.log if l else lambda v: v; ok = np.isfinite(T(p)); f, p, e, h = T(f), T(p)[ok], T(y) - T(f), (T(z) - T(p))[ok]; assert np.isfinite(e).all()
        s = e.std() + 1e-300; m, d = f.mean(), f.std() + 1e-300; u, v = (f - m) / d, np.clip((p - m) / d, -3, 3); w = lambda q: q / q.std(); A.append(w(h)); P.append(p); B.append(w(z - g)); Q.append(g)
        c = dens(0, 0)([0, 0, 9], v, h / s)
        for k, t, i in (("t", 1, 0), ("uneven", 0, 1), ("both", 1, 1)): F = dens(t, i); q = minimize(lambda q: F(q, u, e / s).mean(), [0, 0, 2.], method="Nelder-Mead", options=dict(maxiter=600)).x; L[k].append(c - F(q, v, h / s))
    rk = lambda P: np.concatenate([stats.rankdata(p) / len(p) for p in P]); a1, b1 = shape(rk(P), np.concatenate(A)); a2, b2 = shape(rk(Q), np.concatenate(B))
    return dict(set=n, N=sum(map(len, A)), lognormal=int(ln), kurt=a1, ratio=b1, kurt_gbm=a2, ratio_gbm=b2) | {k: float(np.median([np.mean(x) for x in v])) for k, v in L.items()}
if __name__ == "__main__":
    J = []
    for m, new in (("real_cv_report", False), ("real_new_report", True)):
        G = collections.defaultdict(list); [G[r["dataset"]].append(r) for r in __import__(m).rows() if r["method"] in ("ours", "gbm") and r["split"][0] == "f" and r["status"] == "ok"]; J += [(n, new, R) for n, R in G.items() if len(R) == 10]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as P: E = P.map(job, J, chunksize=1)
    json.dump(E, open("results/real_noise.json", "w")); T = {t["set"]: t for t in json.load(open("results/real_tags.json"))}; K = ("kurt", "ratio", "kurt_gbm", "ratio_gbm", "t", "uneven", "both"); print("| set | cell | rows | lognormal folds | " + " | ".join(K) + " |\n|---|---|---|---|" + "---|" * len(K)); [print(f"| {r['set']} | {'wide, ' * T[r['set']]['wide']}{T[r['set']]['tag']} | {r['N']} | {r['lognormal']} | " + " | ".join(f"{r[k]:.2f}" for k in K) + " |") for r in sorted(E, key=lambda r: -r["both"])]
    print("\nmedian:", {k: round(float(np.median([r[k] for r in E])), 3) for k in K}, len(E), "sets; > .05 nats per row:", {k: sum(r[k] > .05 for r in E) for k in ("t", "uneven", "both")}, "kurtosis > 1:", sum(r["kurt"] > 1 for r in E), "gbm", sum(r["kurt_gbm"] > 1 for r in E), "ratio beyond 1.5:", sum(abs(np.log(r["ratio"])) > np.log(1.5) for r in E), "gbm", sum(abs(np.log(r["ratio_gbm"])) > np.log(1.5) for r in E))
