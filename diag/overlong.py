"""The overlong answers: our answer, the truth, the best short state scored on the way, and what every added symbol earns.   usage: BLOCK= DUMP= python diag/overlong.py ROWS.jsonl SEED..
size = operators + leaves + constants + one coefficient per root.  front: best score at each size (sizes that beat every smaller one): lev = log evidence, bits = log prior in nats.
chi2 = rss / (N sd^2) with the true noise sd.  cond = condition number of the scaled Jacobian (the fit is refused above 1e5).  cancel = sum |b_k| sd(root_k) / sd(fit)."""
import sys, os, json, pickle, numpy as np; sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; sys.argv, A = sys.argv[:1] + ["x"], sys.argv[1:]
import periodic_diag as D, model as M, infer as I, bench_unified as U
size = lambda top, trees: top + sum(len(M.nodes(e)) + M.nth(e) + 1 for e in trees)
def look(m, top, trees, v, sd): K = len(trees); l, v2, J = m.fit(top, trees, v[1 + K:]); G = m.design(trees, v[1 + K:]); mu = G @ v[:1 + K]; r = m.y - (np.exp(mu) if top else mu); return dict(chi2=float((r @ r) / m.N / sd ** 2), cond=float(np.linalg.cond(J / np.linalg.norm(J, axis=0))), cancel=float((np.abs(v[1:1 + K]) * G[:, 1:].std(0)).sum() / mu.std()), maxb=float(np.abs(v[1:1 + K]).max()))
if __name__ == "__main__":  # the full front, law by law
    R = {r["seed"]: r for r in map(json.loads, open(A[0]))}
    for s in map(int, A[1:]):
        if s not in R: continue
        r = R[s]; q = r["runs"][r["noise"]]; X, y = D.data(s); sd = D.T[s]["sd"]; m = I.Model(X, y, "normal"); m.Pf = X; C = [c for c in pickle.load(open(f"{os.environ['DUMP']}/{s}.{r['noise']}.pkl", "rb")) if c[4] is not None and np.isfinite(c[2]) and c[1]]
        t = max((x for x in (r["runs"]["normal"]["truth"], r["runs"]["normal"]["cleaned"]) if x), key=lambda x: x["lp"]); print(f"\n{s}  {r['truth']}   [{r['noise']}, test error {r['mse_test']:.4g}]   truth lp {t['lp']:.1f} (lev {t['lev']:.1f}, prior {t['lpr']:.1f})   ours {r['lp']:.1f}   gap {t['lp'] - r['lp']:.1f}")
        best = -np.inf
        for c in sorted(C, key=lambda c: (size(c[0], c[1]), -c[2] - c[3])):
            lp = c[2] + c[3]
            if lp > best + 1e-6:
                n = size(c[0], c[1]); w = look(m, c[0], c[1], np.array(c[4]), sd) if r["noise"] == "normal" else {}; print(f"   size {n:3d} lp {lp:9.1f} lev {c[2]:9.1f} prior {c[3]:7.1f} " + " ".join(f"{k} {v:.3g}" for k, v in w.items()) + "  " + ("exp: " if c[0] else "") + " + ".join(M.show(e) for e in c[1])[:120]); best = lp
