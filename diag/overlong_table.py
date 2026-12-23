"""One line per overlong answer: truth, ours, best short state seen (size <= truth's size + 2), nats per added symbol, and the same gains by 5-fold cross-validation (no prior, no evidence formula).
cv = sum over held-out points of log N(y; prediction, sd) with the TRUE sd (refit on 4/5 from the stored constants).   usage as overlong.py"""
import overlong as O, sys, os, json, pickle, numpy as np, periodic_diag as D, infer as I, bench_unified as U
from ast import literal_eval
def cv(X, y, noise, top, trees, v, sd):
    f, out, K = np.random.default_rng(0).permutation(len(y)) % 5, 0., len(trees)
    for k in range(5):
        m = I.Model(X[f != k], y[f != k], noise); _, w, _ = m.fit(top, trees, v[1 + K:]); mu = m.design(trees, w[1 + K:], X[f == k]) @ w[:1 + K]; mu = np.exp(mu) if top else mu; r = y[f == k] - mu; out -= .5 * float(np.minimum((r / sd) ** 2, 1e4).sum())
    return out
R = {r["seed"]: r for r in map(json.loads, open(O.A[0]))}; L = [int(s) for s in O.A[1:] if int(s) in R]; print("| law | truth lp (size) | ours (size) | truth - ours | best short seen (size) | nats per added symbol | prior ours / truth | CV gain long v short | evidence gain | CV truth - ours | chi2 ours / short |\n|" + "---|" * 11); g = []
for s in L:
    r = R[s]; X, y = D.data(s); sd = D.T[s]["sd"]; nz = r["noise"]; C = [c for c in pickle.load(open(f"{os.environ['DUMP']}/{s}.{nz}.pkl", "rb")) if c[4] is not None and np.isfinite(c[2]) and c[1]]
    m = I.Model(X, y, "normal"); m.Pf = X; a, c = D.truth(m, s); t = max([a, c], key=lambda x: x.lp); nt = O.size(t.top, t.trees); b = max(C, key=lambda c: c[2] + c[3]); sh = max((c for c in C if O.size(c[0], c[1]) <= nt + 2), key=lambda c: c[2] + c[3]); nb, ns = O.size(b[0], b[1]), O.size(sh[0], sh[1]); lp = lambda c: c[2] + c[3]
    q = [cv(X, y, *z, sd) for z in ((nz, b[0], b[1], np.array(b[4])), (nz, sh[0], sh[1], np.array(sh[4])), ("normal", t.top, t.trees, t.v))]; mm = I.Model(X, y, nz); ch = [float(((y - (np.exp(e) if c[0] else e)) ** 2).mean() / sd ** 2) for c in (b, sh) for e in [mm.design(c[1], np.array(c[4])[1 + len(c[1]):]) @ np.array(c[4])[:1 + len(c[1])]]]
    g.append((t.lp - lp(b), (lp(b) - lp(sh)) / (nb - ns))); print(f"| {s} {r['truth'][:44]} | {t.lp:.0f} ({nt}) | {lp(b):.0f} ({nb}) | {t.lp - lp(b):+.0f} | {lp(sh):.0f} ({ns}) | {g[-1][1]:.1f} | {b[3]:.0f} / {t.lpr:.0f} | {q[0] - q[1]:+.0f} | {b[2] - sh[2]:+.0f} | {q[2] - q[0]:+.0f} | {ch[0]:.2f} / {ch[1]:.0f} |", flush=True)
print(len(g), "laws; truth above ours in", sum(a > 0 for a, _ in g), "; median gap", np.median([a for a, _ in g]).round(1), "; smallest", min(a for a, _ in g).__round__(1), "; median nats per added symbol", np.median([b for _, b in g]).round(1))
