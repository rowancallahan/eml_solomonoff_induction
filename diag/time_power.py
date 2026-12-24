"""Chance to meet the marks of notes/time_patch.md, simulated from the rows of the last test (results/start_fix/rows.tar.gz unpacked).   AUD, GL as start_grade.py   python diag/time_power.py ROWS.jsonl..
equal: the patch is as good as main-next (main-next and the start_fix version swapped at random per law: real run-to-run size of differences, although a little too large).
better k: main-next's own answers without its overruns, and a share k of the laws that only a331ec8 has right (by the equation) won back; overruns 2 of 200 at random."""
import sys, os; F = [os.path.abspath(f) for f in sys.argv[1:]]; import start_grade as S, numpy as np; PO = S.PO; PO.DRAWS = 3000; rng = np.random.default_rng(0)
S.R.LIMIT = 1e9; import family_grade as FG; FG.LIMIT = 1e9; Q, G = S.grade(F); sec = {(r["block"], r["method"], r["seed"]): r["secs"] for r in Q}; q = {(g["block"], g["arm"], g["seed"]): g for g in G}; lo, hi = S.lo, S.hi
def arr(b, m): K = S.D.J["seeds"][b]; r = np.array([float(q[b, m, s]["right"]) for s in K]); e = np.array([q[b, m, s]["mse_in"] for s in K]); f = np.array([sec[b, m, s] > 125 for s in K]); return r, e, f
late = lambda a: (np.where(a[2], 0., a[0]), np.where(a[2], 1., a[1])); O, N, X = (arr("n1800", m) for m in ("old", "next", "fix")); N3, X3 = arr("sin200", "next"), arr("sin200", "fix"); n = 200
def marks(p, m, o):  # 1,800 rows; patch, main-next, a331ec8 as (right, error, overrun)
    cmp = lambda a, b: (PO.rate(a[0] > 0, b[0] > 0), PO.error(a[1] - b[1])); safe = lambda r, e: lo(r) > -.03 and hi(e) < .01; (r, e), (r2, e2) = cmp(late(p), late(m)), cmp(late(p), late(o)); eq = [safe(*cmp(p[:2], b[:2])) for b in (m, o)]
    return dict(A=(lo(r) > 0 and np.median(r) >= .03) or (hi(e) < 0 and np.median(e) <= -.01), A_right=lo(r) > 0 and np.median(r) >= .03, A_error=hi(e) < 0 and np.median(e) <= -.01, A_safe=safe(r, e), B=safe(r2, e2), C_next=eq[0], C_old=eq[1])
def draw(kind, k=0.):
    i = rng.integers(0, n, n); m, o, x = (tuple(v[i].copy() for v in a) for a in (N, O, X))
    if kind == "equal": s = rng.random(n) < .5; return tuple(np.where(s, a, b) for a, b in zip(m, x)), tuple(np.where(s, b, a) for a, b in zip(m, x)), o
    w = (o[0] > 0) & (m[0] == 0) & (rng.random(n) < k); return (np.where(w, 1., m[0]), np.where(w, o[1], m[1]), rng.random(n) < .01), m, o
for name, kind, k in (("equal", "equal", 0), ("better, only no overruns", "b", 0.), ("better, and half of the lost laws", "b", .5), ("better, and all lost laws", "b", 1.)):
    M = [marks(*draw(kind, k)) for _ in range(400)]; f = lambda *c: round(float(np.mean([all(z[x] for x in c) for z in M])), 2); print(f"{name}: better than main-next {f('A')} (right {f('A_right')}, error {f('A_error')}), not worse than it {f('A_safe')} | not worse than a331ec8 {f('B')} | equation alone, against main-next {f('C_next')}, a331ec8 {f('C_old')} | all of these {f('A', 'A_safe', 'B', 'C_next', 'C_old')}", flush=True)
ok = 0
for _ in range(400): i = rng.integers(0, n, n); s = rng.random(n) < .5; a, b = (tuple(np.where(t, u[i], v[i]) for u, v in zip(N3, X3)) for t in (s, ~s)); ok += lo(PO.rate(a[0] > 0, b[0] > 0)) > -.03 and hi(PO.error(a[1] - b[1])) < .01
print("300 rows, equal: not worse", ok / 400)
