"""Offline check, no search: the dense linear state that class Linear (infer.py) already has, y = a + X b + e with b ~ N(0, lam s2) on every standardised input, as ONE more hypothesis beside the graphs of the default model.
Its log evidence is Linear.fit's; prior odds 1 : 1 against all graphs together (a graph's own prior stays inside its half). The reported model is the one with the higher lp. Uses the stored fits: lp and predictions of `ours`. usage: python dense_check.py new|old"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, numpy as np, infer as I; from multiprocessing import Pool
def dense(X, y, Z):
    m = I.Linear(X, y); s = m.cache[0, tuple(sorted((("x", j) for j in range(m.p)), key=repr))]; J = [e[1] for e in s.trees]; return s.lev, s.v[0] + Z[:, J] @ s.v[1:]
def job(a):
    r, new = a; D = __import__("real_new" if new else "real_cv"); X, y, Z, z = D.split(r["dataset"], r["split"]); lev, p = dense(X, y, Z); o = r["out"]["ours"]; q = np.array(o["pred"], float); b = np.mean((z - (y.mean() if new else np.median(y))) ** 2)
    f = lambda v: min(1., float(np.mean((v - z) ** 2) / b)) if np.isfinite(v).all() else 1.; return r["dataset"], r["split"], lev - o["lp"], f(q), f(p)
if __name__ == "__main__":
    new = sys.argv[1] == "new"
    if new: import real_new_report as T
    else: import real_cv_report as T
    J = [(r, new) for r in T.rows() if r["method"] == "ours" and r["status"] == "ok" and r["split"][0] == "f"]
    with Pool(2) as P: R = P.map(job, J, chunksize=1)
    assert len(R) == len(J) and all(R)
    print("| set | dense - ours, log evidence (nats), mean | folds dense wins | error ours | error dense | error of the higher lp |\n|---|---|---|---|---|---|"); A = []
    for n in dict.fromkeys(r[0] for r in R): Q = np.array([r[2:] for r in R if r[0] == n]); w = np.where(Q[:, 0] > 0, Q[:, 2], Q[:, 1]); A.append([Q[:, 1].mean(), Q[:, 2].mean(), w.mean()]); print(f"| {n} | {Q[:, 0].mean():+.1f} | {(Q[:, 0] > 0).sum()} / {len(Q)} | {A[-1][0]:.3f} | {A[-1][1]:.3f} | {A[-1][2]:.3f} |")
    print("| mean | | | " + " | ".join(f"{v:.3f}" for v in np.mean(A, 0)) + " |")
