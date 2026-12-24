"""Chance that an equally good repair meets the marks of notes/start_fix.md, by simulation.   AUD, GL as for start_grade.py   python diag/start_power.py
Differences come from real pairs of the last sine test (240 laws, 200 family sets; a331ec8 and the candidate): per set the two versions are swapped at random, so neither is better.  'busy' = as many changed answers as there, 'half' = every second changed set made equal.
Model: at 1,800 rows the repair is as good as a331ec8, at 300 rows and on the family as good as main-next.  main-next at 1,800 rows, against a331ec8: loses L of 100 laws, gains G; the repair is right on a lost law unless a random change took it.  Time (mark 3d) is taken as met."""
import os, sys, json, io, contextlib, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ["AUD"]; os.environ.setdefault("NL", "/x"); os.chdir(os.environ["GL"]); sys.path[:0] = [f"{A}/audit", os.environ["GL"], HERE]
import posterior as PO, sine_grade as SG; PO.DRAWS = 4000; T = 400; rng = np.random.default_rng(0); J = lambda f, a: {q["seed"]: q for q in map(json.loads, open(f"{A}/results/{f}.jsonl")) if q["arm"] == a}
O, C, FO, FC = J("sine240_base", "ours"), J("sine240_cand", "cand"), J("sine240_fam", "ours"), J("sine240_fam", "cand"); K, FK = sorted(O), sorted(FO)
R = np.array([[float(Q[s]["right"]) for s in K] for Q in (O, C)]); E = np.array([[Q[s]["mse_in"] for s in K] for Q in (O, C)]); lo, hi = (lambda z: np.percentile(z, 10)), (lambda z: np.percentile(z, 90))
def pair(n, keep):  # right and error of two equally good versions on n laws
    i = rng.integers(0, len(K), n); s = rng.integers(0, 2, n); t = np.where(rng.random(n) < keep, 1 - s, s); return R[s, i], R[t, i], E[s, i], E[t, i]
def fam(keep, twice=True):  # 400 (or 200) sets, drawn with replacement from the 200
    X, Y = {}, {}; L = [(s, k) for k in range(1 + twice) for s in FK]
    for z in L: s = FK[rng.integers(0, len(FK))]; p = [FO[s], FC[s]]; a = rng.integers(0, 2); b = 1 - a if rng.random() < keep else a; X[z], Y[z] = p[a], p[b]
    with contextlib.redirect_stdout(io.StringIO()): return all(SG.harm(X, Y).values())
f = {k: np.mean([fam(k) for _ in range(150)]) for k in (1., .5, .25)}
for name, keep in (("busy", 1.), ("half", .5), ("quarter", .25)):
    one, three = [], []
    for _ in range(T):
        r, o, er, eo = pair(200, keep); a, b = lo(PO.rate(r > 0, o > 0)) > -.03, hi(PO.error(er - eo)) < .01; M2 = {}
        for L, G in ((.05, .02), (.10, .02), (.10, .05)): u = rng.random(200); nx = np.where((o > 0) & (u < L / max(o.mean(), .01)), 0., np.where((o == 0) & (u < G / max(1 - o.mean(), .01)), 1., o)); lost = (o > 0) & (nx == 0); M2[L, G] = lost.sum() < 3 or 2 * (r[lost] > 0).sum() >= lost.sum() and r.sum() > nx.sum()
        one.append((a, b, *M2.values()))
        for n in (100, 200): r, o, er, eo = pair(n, keep); three.append((n, r.sum() >= o.sum() - 3, lo(PO.rate(r > 0, o > 0)) > -.03, hi(PO.error(er - eo)) < .01))
    P = np.array(one, float); print(f"{name}: 1a {P[:, 0].mean():.2f}, 1b {P[:, 1].mean():.2f}, both {P[:, :2].all(1).mean():.2f} | family, 200 sets {np.mean([fam(keep, False) for _ in range(150)]):.2f}, 400 sets {f[keep]:.2f}")
    for n in (100, 200): q = np.array([t[1:] for t in three if t[0] == n], float); print(f"  sin/cos, {n} laws: 3a {q[:, 0].mean():.2f}, 3b {q[:, 1].mean():.2f}, 3c {q[:, 2].mean():.2f}, all {q.all(1).mean():.2f}"); w = q.all(1).mean()
    for j, (L, G) in enumerate(M2): print(f"  main-next loses {L:.0%}, gains {G:.0%}: mark 2 {P[:, 2 + j].mean():.2f}, 1 + 2 {P[:, [0, 1, 2 + j]].all(1).mean():.2f}, WHOLE TEST {P[:, [0, 1, 2 + j]].all(1).mean() * w * f[keep]:.2f}")
