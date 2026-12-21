"""The informed move with forced pool trees and a strong random tilt: the log ratio it reports = log(freq back / freq forth) (check_v2.kernelcheck's test, tilt on), and visits = posterior mass."""
import collections, numpy as np, graph_eml as G, bench_classic as BC
x = ("x", 0); ln = ("ln", x); X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); m = G.Model(X, y); m.extra = [("sin", ("exp", ("sq", x))), ("cos", ("sc", ("exp", x))), ("ln", ("sh", ("sin", x)))]; m.build(level=0)
assert all(e in m.tix for e in m.extra); m.tilt = np.random.default_rng(0).uniform(0, 4, len(m.pt)); n = 12000
class Rec(G.Chain):
    def mh(s, st2, lq): s.log.append((st2, lq))
def props(st, seed): ch = Rec(st, 1., seed); ch.log = []; [m.informed(ch) for _ in range(n)]; return {s: (k / n, [l for t, l in ch.log if t is s][0]) for s, k in collections.Counter(s for s, _ in ch.log).items()}
x0 = m.state(0, [(ln, None)]); P = props(x0, 1)
for x2 in sorted([s for s in P if s is not x0], key=lambda s: -P[s][0])[:5]:
    b = props(x2, 2)[x0][0]; f, lq = P[x2]; se = np.sqrt(1 / (n * b) + 1 / (n * f)); print(" + ".join(map(G.show, x2.trees)), "empirical %.3f used %.3f se %.3f" % (np.log(b / f), lq, se)); assert abs(np.log(b / f) - lq) < 4 * se
ch = G.Chain(x0, 1., 3); V = collections.Counter(); m.wrapq = None
for i in range(12000): ch.mv = "i"; m.informed(ch); V[ch.st] += i >= 2000
S = [s for s in m.cache.values() if np.isfinite(s.lp)]; top = sorted(S, key=lambda s: -s.lp)[:6]; a = np.array([V[s] for s in top], float); b = np.exp([s.lp - top[0].lp for s in top]); print("share of visits", (a / a.sum()).round(3), "mass", (b / b.sum()).round(3)); assert np.abs(a / a.sum() - b / b.sum()).max() < .06
