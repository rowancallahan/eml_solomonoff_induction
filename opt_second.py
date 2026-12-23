"""Does a second knob matter, given w?   python opt_second.py KIND W DIR ..    KIND = family:L | family:M | family:N | laws | near (SYN) | trig (laws with sin / cos; reported on those whose truth is among the saved states); W = best w for that kind ('0': now).  GA, NP.   Rule: notes/prior_optimization.md"""
import os, sys, glob, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); GA = os.environ["GA"]; sys.path[:0] = [HERE, GA + "/audit", GA]
import numpy as np, model, infer, bench_unified as B, opt_prior as O, opt_run as R, family as F, decide as DE, family_grade as G; from multiprocessing import Pool; assert model.__file__.startswith(HERE)
GRID = [(1., 0.)] + [(s, 0.) for s in (.5, .7, 1.4, 2.)] + [(1., d) for d in (-2., -1., 1., 2.)]; TRIG = ("sin", "cos")
trig = lambda e: (e[0] in TRIG) + sum(map(trig, model.kids(e)))
def lp(q, w, s, d, nt):  # operator prices s * bits, sin / cos + d; everything else as in opt_prior.Set.lp at t = 0, c = 1
    L0, L = O.lz(s), np.log2(1.25 + sum(2. ** -(s * b + d * (o in TRIG)) for o, b in model.BITS.items())); m = q.K - q.nx
    return q.lp((0., w or O.W0, s, 1.)) - O.LN2 * ((L - L0) * q.n + d * nt) + m * (np.log(1 - 2. ** -(L0 + 1)) - np.log(1 - 2. ** -(L + 1)))
def one(a):
    kind, w, f = a; z = pickle.load(open(f, "rb")); s = z["seed"]; fam = kind.startswith("family"); D = F.draw(s) if fam else R.near(s) if kind == "near" else R.law(s)
    if fam and D["meta"]["cell"] != kind[-1]: return None
    m = infer.Model(D["X"], D["y"], z["noise"]); q = O.Set(z, m.N, m.p, m.c0); nt = np.array([sum(map(trig, t[1])) for t in z["states"]]); assert np.allclose(lp(q, 0., 1., 0., nt), [t[2] + t[3] for t in z["states"]], atol=1e-6, rtol=0); I = [int(np.argmax(lp(q, w, s_, d, nt))) for s_, d in GRID]; g = {}
    for i in set(I):
        st = model.State(*z["states"][i])
        if fam: h = G.grade(DE.eq(st, m.p, D["X"]), D); g[i] = h["mse_in"], h["right"], h["mild_found"]
        else: g[i] = R.capped(B.pred(st, D["Xt"]), D["ft"]), B.check(dict(st=st, m=m), D["Xt"], D["ft"], 1e-6)[0], 0
    if kind == "trig" and not any(R.capped(B.pred(model.State(*t), D["Xt"]), D["ft"]) < .01 and B.check(dict(st=model.State(*t), m=m), D["Xt"], D["ft"], 1e-6)[0] for t in z["states"][:400]): return "no truth"
    return [g[i] for i in I]
def split(E, sign):  # E: sets x settings (0 = no second knob); the setting chosen on one half, its gain on the other
    rng = np.random.default_rng(0); out = []
    for _ in range(200): p = rng.permutation(len(E)); h = len(E) // 2; out += [sign * (E[b][:, int(np.argmax(sign * E[a].mean(0)))].mean() - E[b][:, 0].mean()) for a, b in ((p[:h], p[h:]), (p[h:], p[:h]))]
    return float(np.mean(out))
if __name__ == "__main__":
    kind, w, dirs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    with Pool(int(os.environ.get("NP", 1))) as P: Q = P.map(one, [(kind, w, f) for d in dirs for f in sorted(glob.glob(d + "/*.pkl"))], chunksize=1)
    if kind == "trig": print(f"{sum(q == 'no truth' for q in Q)} of {len(Q)} laws: the truth is not among the best 400 saved states (checked where the error is below .01); left out")
    Q = np.array([q for q in Q if isinstance(q, list)], float)
    print(f"\n{kind}, w = {w or O.W0:.3g}, {len(Q)} sets\n| | " + " | ".join(f"s {s:g}, d {d:+g}" for s, d in GRID) + " |\n|" + "---|" * (len(GRID) + 1)); [print(f"| {n} | " + " | ".join(f"{v:{f}}" for v in h(Q[..., k], axis=0)) + " |") for n, k, h, f in (("error", 0, np.mean, ".4f"), ("right", 1, np.sum, ".0f"), ("mild found", 2, np.sum, ".0f"))]
    for n, c in (("s, all operator prices", [0, 1, 2, 3, 4]), ("d, sin and cos", [0, 5, 6, 7, 8])): e, r = split(Q[:, c, 0], -1), split(Q[:, c, 1], 1); print(f"{n}: gain on the other half: error {e:+.4f}, right answers {100 * r:+.1f} points -> {'MATTERS' if e > .01 or r > .03 else 'does not matter'}")
