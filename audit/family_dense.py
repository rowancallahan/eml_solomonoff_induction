"""Dense block: truths that are NOT sparse.  Definition, reasons, grade: notes/family_plan.md.  Same interface, inputs, N, correlation and noise as family.py (read with FAMILY=family_dense).
y = c + dense part + large terms + noise.  By seed mod 10: 4 D = dense part only, 3 X = dense part + 1-5 large linear terms, 3 S = the same + 1-2 mild terms of family.py's list.
usage: family_dense.py test | examples SEED..; development seeds open, TEST needs FROZEN"""
import os, sys, collections, numpy as np, family as F0
from family import value, inputs, TXT, KINDS, SHARE, digest
DEV, TEST, SALT, CELL = range(840_000, 840_200), range(845_000, 845_100), 20261225, "DXSDXSDXSD"
def draw(seed):
    assert seed in DEV or seed in TEST and os.environ.get("FROZEN"), "sealed until a version is frozen"; rng = np.random.default_rng([seed, SALT]); cell = CELL[seed % 10]; k, m = (0 if cell == "D" else int(rng.integers(1, 6))), (int(rng.integers(1, 3)) if cell == "S" else 0)
    loguni = lambda a, b: int(round(np.exp(rng.uniform(np.log(a), np.log(b))))); p, N = loguni(20, 1000), loguni(50, 500); positive = bool(rng.random() < .5); rho = float(rng.choice([0, 0, .5, .8])); noise = float(rng.choice([.1, .3, 1.]))
    X, Xt, Xe = (inputs(rng, n, p, rho, positive, w) for n, w in ((N, False), (2000, False), (2000, True))); share = 1. if rng.random() < .5 else float(rng.uniform(.5, 1)); J = np.sort(rng.choice(p, max(k + 2, round(share * p)), replace=False))  # inputs that carry a small effect: all, or 50 to 100%
    S = [int(j) for j in rng.choice(p, k, replace=False)]; T = [dict(kind="lin", inputs=[j], w=None, dense=False) for j in S]; ok = [q for q in KINDS if positive or q not in ("log", "ratio")]; sh = np.array([SHARE[KINDS.index(q)] for q in ok]); sh /= sh.sum(); have = set()
    while len(T) < k + m:
        q = str(rng.choice(ok, p=sh)); I = [int(i) for i in rng.choice(p, 2 if q in ("inter", "ratio") else 1, replace=False)]; I = sorted(I) if q == "inter" else I
        if (q, *I) not in have: have.add((q, *I)); T.append(dict(kind=q, inputs=I, w=float(f"{rng.uniform(1, 3):.3g}") if q in ("sin", "cos") else None, dense=False))
    for t in T: e = float(np.exp(rng.uniform(np.log(.3), 0)) * rng.choice([-1, 1])); t["b"] = float(f"{e / value(t, Xt).std():.4g}")
    big = lambda Z: sum((t["b"] * value(t, Z) for t in T), np.zeros(len(Z))); b = rng.standard_normal(len(J)); h = 1. if not T else float(rng.uniform(.2, .6)); s = np.std(Xt[:, J] @ b); b = b / s * (1. if not T else np.std(big(Xt)) * np.sqrt(h / (1 - h)))  # h = the dense part's share of the signal's variance
    b = np.array([float(f"{q:.4g}") for q in b]); own = {t["inputs"][0]: t for t in T if t["kind"] == "lin"}; tiny = lambda Z: Z[:, J] @ b
    A = np.column_stack([np.ones(N)] + [value(t, X) for t in T]); sd_f = float((big(Xt) + tiny(Xt)).std()); sd = noise * sd_f; c = 0. if rng.random() < .25 else float(f"{rng.uniform(-2, 2) * sd_f:.4g}"); total = np.sqrt(sd ** 2 + np.var(tiny(Xt)))
    for t, q in zip(T, np.sqrt(np.diag(np.linalg.inv(A.T @ A)))[1:]): M = p * (p - 1) / 2 if len(t["inputs"]) == 2 else p; t["t"] = round(abs(t["b"]) / float(total * q), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(M)) + 2)  # the dense part counts as noise here
    large = [dict(t) for t in T]
    for j, v in zip(J, b):
        if int(j) in own: own[int(j)]["b"] = float(own[int(j)]["b"] + v)
        else: T.append(dict(kind="lin", inputs=[int(j)], w=None, dense=True, b=float(v), t=0., seen=False))
    g = lambda Z: sum(t["b"] * value(t, Z) for t in T); f = c + g(X); D = dict(X=X, y=f + sd * rng.standard_normal(N), Xt=Xt, ft=c + g(Xt), Xe=Xe, fe=c + g(Xe), truth=" + ".join([repr(c)] * (c != 0) + [f"{t['b']!r}*" + ("x{}/x{}".format(*[i + 1 for i in t["inputs"]]) if t["kind"] == "ratio" else TXT[t["kind"]].format(*[i + 1 for i in t["inputs"]], w=t["w"])) for t in T]))
    D["meta"] = dict(seed=seed, cell=cell, p=p, N=N, k=k, m=m, positive=positive, rho=rho, noise=noise, sd=sd, c=c, carrying=len(J), dense_share=h, prior_sd=float(np.std(b)), large=large, terms=T); assert all(np.isfinite(D[q]).all() for q in ("X", "y", "Xt", "ft", "Xe", "fe")); return D
if __name__ == "__main__":
    if sys.argv[1] == "examples":
        for s in map(int, sys.argv[2:]): M = (D := draw(s))["meta"]; print(s, M["cell"], f"p={M['p']} N={M['N']} rho={M['rho']} noise={M['noise']}", "U(.5,5)" if M["positive"] else "N(0,1)", f"| {M['carrying']} inputs carry small effects, {M['dense_share']:.0%} of the variance | large:", [(t["kind"], [i + 1 for i in t["inputs"]], t["b"], "detectable" if t["seen"] else "no") for t in M["large"]])
    if sys.argv[1] == "test":
        M = [draw(s)["meta"] for s in DEV]; C = collections.Counter; assert digest(draw(840_003)) == digest(draw(840_003)); L = [t for m in M for t in m["large"]]; print(C(m["cell"] for m in M), "N < p:", sum(m["N"] < m["p"] for m in M), "all inputs carry:", sum(m["carrying"] == m["p"] for m in M), "large terms", C(t["kind"] for t in L), "detectable %.2f" % np.mean([t["seen"] for t in L]))
        for s in range(840_000, 840_010): D = draw(s); e = {f"x{j + 1}": D["Xe"][:, j] for j in range(D["meta"]["p"])} | dict(sin=np.sin, cos=np.cos, log=np.log); assert np.allclose(eval(compile(D["truth"], "t", "eval"), {"__builtins__": {}}, e), D["fe"], rtol=1e-9, atol=1e-9 * D["ft"].std())
        print("ok")
