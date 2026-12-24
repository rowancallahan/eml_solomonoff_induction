"""Recount of real-data's shares on both scales from raw rows and data, with own evidence and rebuilt equations (rule: notes/together.md on real-data).  usage: PYTHONPATH=a331ec8 + main_next.patch + dense6.patch : this directory   shares_check.py ROWS.jsonl .."""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, multiprocessing, numpy as np
def one(r):
    np.seterr(all="ignore"); import family, family_dense, together_check as C, infer as I, bench_unified as U, rand_diag as RD; s = r["seed"]; D = (family if s < 840_000 else family_dense).draw(s); X, y0, Xt, ft = D["X"], D["y"], D["Xt"], D["ft"]; m0, d0 = (y0.mean(), y0.std()) if r["log"] else (0., 1.); y = np.exp((y0 - m0) / d0) if r["log"] else y0
    back = lambda v: np.log(np.maximum(v, 1e-300)) * d0 + m0 if r["log"] else v; err = lambda v: float(np.mean((back(v) - ft) ** 2) / ft.var()); ln = r["dense_noise"] == "lognormal"; q, a, b = C.ridge(X, np.log(y) if ln else y); v = a + Xt @ b
    m = I.Model(X, y, r["noise"]); m.Pf = X; top, t = RD.parse(r["key"]); st = m.state(top, [(e, None) for e in t]); F = [m.fit(top, st.trees, th) for th in C.starts(st.trees, X)]; F = max(F, key=lambda q: q[0]) if F else None; st = I.State(top, st.trees, F[0], m.lprior(top, st.trees), F[1]) if F and F[0] > st.lev + 1e-6 else st; gap = r["logZ"] - st.lp; st = m.icept(st)
    return dict(seed=s, log=r["log"], lead=q - (np.log(y).sum() if ln else 0) - r["logZ"], dense=err(np.exp(v) if ln else v), eq=err(U.pred(st, Xt)), gap=gap)
if __name__ == "__main__":
    import bench_unified as U; Q = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; R = {(r["log"], r["seed"]): r for r in Q}; K = [*range(810_000, 810_200), *range(840_000, 840_100)]; assert len(Q) == len(R) == 600 and set(R) == {(l, s) for l in (False, True) for s in K}
    with multiprocessing.Pool(4) as P: C = {(o["log"], o["seed"]): o for o in P.map(one, Q, chunksize=4)}
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-6); print("largest difference of a lead", max(abs(C[k]["lead"] - R[k]["nats"]) for k in R)); [print(n, "error: agree to 1e-5 in", sum(rel(C[k][n], R[k][n]) < 1e-5 for k in R), "of 600; others", [(k, R[k]["key"][:50], round(R[k][n], 4), round(C[k][n], 4), round(C[k]["gap"], 2)) for k in R if rel(C[k][n], R[k][n]) >= 1e-5][:8]) for n in ("dense", "eq")]
    new = {}
    for log in (False, True):
        for t in (0, 5, 10, 20, 30, 50): d, e = (sum(R[log, s]["nats"] > t for s in K if (s >= 840_000) == b) for b in (True, False)); new[log, t] = d / 100 / (d / 100 + e / 200) if d + e >= 20 else new[log, {50: 30, 30: 20, 20: 10, 10: 5, 5: 0}[t]]; print("log" if log else "normal", t, d, e, round(new[log, t], 4))
    mine = {t: round(min(.95, new[False, t], new[True, t]), 2) for t in (0, 5, 10, 20, 30, 50)}; print("by the rule", mine, "| in the patch", dict(U.RIGHT)); assert mine == dict(U.RIGHT)
