"""Two defects of the draft of the time patch (search-additive b00c914), to be run in the folder of the patched code: python time_check.py late (deadline passes while Peel is built: must not crash) | memo (a scan cut by its part must be taken up again when there is time)"""
import sys, time, numpy as np, infer as I
rng = np.random.default_rng(1); X = rng.uniform(.5, 5, (1800, 4)); y = np.sin(X[:, 0] * X[:, 1]) * X[:, 2] + X[:, 3] / X[:, 0] + .05 * rng.standard_normal(1800) + 3 * X[:, 0]
def fresh(b): m = I.Model(X, y); m.budget = b; m.t_end = time.time() + b; return m
if sys.argv[1] == "late":  # the deadline passes while Peel is built
    m = fresh(120); st = m.state(0, [(("x", 0), ())]); J = I.Peel.__init__
    def init(s, *a, **k): J(s, *a, **k); m.t_end = time.time() - .01
    I.Peel.__init__ = init; r = I.peel(m, st); print("late: no crash, lp", round(r[0].lp, 1))
else:  # is a scan cut by its part ever taken up again?
    m = fresh(1e9); P = I.Peel(m, range(4)); t = time.time(); full = P.pursue(); T = time.time() - t; print("scan complete:", round(T, 1), "s, lp", round(full.lp, 1))
    m = fresh(1.8 * T); P = I.Peel(m, range(4)); a = m.part(6, P.pursue); m.t_end = time.time() + 1e6; Q = I.Peel(m, range(4)); t = time.time(); b = Q.pursue(); print("cut at 30%: lp", round(a.lp, 1), "| asked again with unlimited time: lp", round(b.lp, 1), "after", round(time.time() - t, 3), "s"); assert b.lp > a.lp + 1, "the cut scan is remembered as finished"
