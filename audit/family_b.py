"""Breadth block "outside the training recipe": same goal as family.py (sparse linear, some mild terms), other inputs, noise, terms and effect sizes.  Same interface as family.py, so family_grade.py reads it with FAMILY=family_b.
SEALED: seeds 830,000-830,099 need FROZEN; 839,000-839,099 were used by the auditor to test this file and count for nothing."""
import os, sys, json, hashlib, collections, numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
DEV, TEST, SALT = range(839_000, 839_100), range(830_000, 830_100), 20261224
CELL = "LM" * 9 + "LN"  # as in family.py, so that L, M and N can be compared
TABLE = ("skewed", "counts", "binary", "mixed")  # kind of table, a quarter each: all lognormal | all counts | half 0/1, half normal | each column its own kind and unit
NOISE = ("gauss", "t3", "uneven", "outliers")  # a quarter each; every one has mean 0 and the same overall sd
KINDS = dict(sqrt=.15, decay=.15, satur=.15, step=.10, inter=.20, square=.10, log=.075, ratio=.075)  # 55% new forms, 45% known ones
F = dict(sqrt=lambda a, w: np.sqrt(a), decay=lambda a, w: np.exp(-w * a), satur=lambda a, w: a / (w + a), step=lambda a, w: (a > w).astype(float), inter=lambda a, b, w: a * b, square=lambda a, w: a ** 2, log=lambda a, w: np.log(a), ratio=lambda a, b, w: a / b, lin=lambda a, w: a)
TXT = dict(sqrt="sqrt(x{0})", decay="exp(-{w!r}*x{0})", satur="x{0}/({w!r} + x{0})", step="Heaviside(x{0} - {w!r})", inter="x{0}*x{1}", square="x{0}**2", log="log(x{0})", ratio="x{0}/x{1}", lin="x{0}")
NEEDS = dict(sqrt=("skewed", "uniform", "counts"), decay=("skewed", "uniform", "counts"), satur=("skewed", "uniform", "counts"), step=("skewed", "uniform", "counts", "normal"), square=("skewed", "uniform", "counts", "normal"), log=("skewed", "uniform"))
def value(t, X): return F[t["kind"]](*[X[:, j] for j in t["inputs"]], t["w"])
def text(t): return TXT[t["kind"]].format(*[j + 1 for j in t["inputs"]], w=t["w"])
def column(z, c, wide):  # normal score -> the column's own distribution; wide = the extrapolation range
    u = np.clip(ndtr(z), 1e-12, 1 - 1e-12)
    return c["unit"] * dict(skewed=lambda: np.exp(.8 * z) * (2 if wide else 1), uniform=lambda: 5 + 2.5 * u if wide else .5 + 4.5 * u, counts=lambda: poisson.ppf(u, c["rate"] * (2 if wide else 1)), binary=lambda: (u < c["rate"]).astype(float), normal=lambda: z * (1.5 if wide else 1))[c["kind"]]()
def scores(rng, n, block, load): f = rng.standard_normal((n, block.max() + 1)); return load[block] * f[:, block] + np.sqrt(1 - load[block] ** 2) * rng.standard_normal((n, len(block)))  # one common factor per block
def draw(seed):
    assert seed in DEV or seed in TEST and os.environ.get("FROZEN"), "sealed until a version is frozen"; rng = np.random.default_rng([seed, SALT]); cell = CELL[seed % 20]
    k = 0 if cell == "N" else int(rng.integers(10, 41)) if rng.random() < (1 / 3 if cell == "L" else 1 / 6) else int(rng.integers(1, 9)); m = 0 if cell == "L" else int(rng.integers(1, 4))
    loguni = lambda a, b: int(round(np.exp(rng.uniform(np.log(a), np.log(b))))); p = loguni(max(5, 2 * k), 1000); N = loguni(max(50, 4 * k), 500); table, nk, noise = str(rng.choice(TABLE)), str(rng.choice(NOISE)), float(rng.choice([.1, .3, 1.]))
    kinds = dict(skewed=lambda: ["skewed"] * p, counts=lambda: ["counts"] * p, binary=lambda: list(rng.permutation(["binary", "normal"] * (p // 2 + 1))[:p]), mixed=lambda: list(rng.choice(["skewed", "uniform", "counts", "binary", "normal"], p)))[table]()
    C = [dict(kind=str(q), rate=float(rng.uniform(1, 6) if q == "counts" else rng.uniform(.2, .5)), unit=float(f"{10 ** rng.uniform(-1, 1):.2g}") if table == "mixed" and q not in ("binary", "counts") else 1.) for q in kinds]
    size = int(rng.integers(5, 21)); block = np.arange(p) // size; load = np.sqrt(rng.uniform(.4, .9, block.max() + 1)) * (rng.random(block.max() + 1) < 2 / 3)  # two thirds of the blocks are correlated, .4 to .9 within a block
    X, Xt, Xe = (np.column_stack([column(Z[:, j], C[j], w) for j in range(p)]) for n, w in ((N, False), (2000, False), (2000, True)) for Z in [scores(rng, n, block, load)])
    for j in np.flatnonzero(X.std(0) == 0):
        while X[:, j].std() == 0: X[:, j] = column(rng.standard_normal(N), C[j], False)  # a constant 0/1 column is drawn again: some packages refuse it
    S = [int(j) for j in rng.choice(p, k, replace=False)]; T = [dict(kind="lin", inputs=[j], w=None) for j in S]; can = lambda q: [j for j in range(p) if q == "inter" or C[j]["kind"] in (NEEDS["log"] if q == "ratio" else NEEDS[q])]
    ok = [q for q in KINDS if len(can(q)) >= 2]; sh = np.array([KINDS[q] for q in ok]); sh /= sh.sum(); have = set()
    while len(T) < k + m:
        q = str(rng.choice(ok, p=sh)); U = can(q); V = [j for j in S if j in set(U)]; J = []
        while len(J) < (2 if q in ("inter", "ratio") else 1):
            j = int(rng.choice(V)) if V and rng.random() < .5 else int(rng.choice(U))
            if j not in J: J.append(j)
        J = sorted(J) if q == "inter" else J; a = Xt[:, J[0]]
        w = dict(decay=lambda: rng.uniform(.5, 2) / a.mean(), satur=lambda: rng.uniform(.5, 2) * a.mean(), step=lambda: np.floor(np.quantile(a, rng.uniform(.3, .7))) + .5 if C[J[0]]["kind"] == "counts" else np.quantile(a, rng.uniform(.3, .7))).get(q, lambda: None)(); w = w if w is None else float(f"{w:.3g}")
        if (q, *J) not in have and value(dict(kind=q, inputs=J, w=w), Xt).std() > 0: have.add((q, *J)); T.append(dict(kind=q, inputs=J, w=w))
    spread = str(rng.choice(["equal", "falling"])); E = rng.uniform(.8, 1, len(T)) if spread == "equal" else np.maximum(.05, .75 ** rng.permutation(len(T)))  # nearly equal sizes, or falling by a quarter from one to the next, not below .05
    for t, e in zip(T, E): e = float(e * rng.choice([-1, 1])); t["b"] = float(f"{e / value(t, Xt).std():.4g}"); t["effect"] = round(e, 3)
    g = lambda Z: sum(t["b"] * value(t, Z) for t in T); sd_f = float(g(Xt).std()); c = 0. if rng.random() < .25 else float(f"{rng.uniform(-2, 2) * sd_f:.4g}"); sd = noise * sd_f; f = c + g(X); one = np.ones(N)
    if nk == "uneven": r = np.argsort(np.argsort(f)) / (N - 1); one = .25 + 1.75 * r; one = one / np.sqrt((one ** 2).mean())  # sd grows eightfold from the smallest to the largest f
    eps = rng.standard_normal(N) * one if nk in ("gauss", "uneven") else rng.standard_t(3, N) / np.sqrt(3) if nk == "t3" else rng.standard_normal(N) * np.where(rng.random(N) < .05, 8, 1) / np.sqrt(.95 + .05 * 64)
    A = np.column_stack([np.ones(N)] + [value(t, X) for t in T])
    for i, t in enumerate(T):  # detectable: as in family_plan.md, with the row-wise sd of the noise
        B = np.delete(A, i + 1, 1); a = A[:, i + 1]; r = a - B @ np.linalg.lstsq(B, a, rcond=None)[0]; h = float(r @ r); M = p * (p - 1) / 2 if len(t["inputs"]) == 2 else p; t["t"] = 0. if h < 1e-10 * float(a @ a) else round(abs(t["b"]) * h / float(sd * np.sqrt(((r * one) ** 2).sum())), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(M)) + 2)
    truth = " + ".join([repr(c)] * (c != 0) + [f"{t['b']!r}*{text(t)}" for t in T])
    D = dict(X=X, y=f + sd * eps, Xt=Xt, ft=c + g(Xt), Xe=Xe, fe=c + g(Xe), truth=truth, meta=dict(seed=seed, cell=cell, p=p, N=N, k=k, m=m, table=table, noise_kind=nk, noise=noise, spread=spread, rho=float(size), positive=bool(X.min() > 0), sd=sd, c=c, terms=T)); assert all(np.isfinite(D[q]).all() for q in ("X", "y", "Xt", "ft", "Xe", "fe")); return D
def digest(D): return hashlib.sha256(b"".join(np.ascontiguousarray(D[k]).tobytes() for k in ("X", "y", "Xt", "ft", "Xe", "fe")) + D["truth"].encode()).hexdigest()
if __name__ == "__main__":
    if sys.argv[1] == "test":
        M = [draw(s)["meta"] for s in DEV]; C = collections.Counter; T = [t for m in M for t in m["terms"]]; assert digest(draw(839_003)) == digest(draw(839_003))
        for q in ("cell", "table", "noise_kind", "noise", "spread"): print(q, dict(C(m[q] for m in M)))
        print(dict(C(t["kind"] for t in T)), "detectable: linear %.2f mild %.2f" % tuple(np.mean([t["seen"] for t in T if (t["kind"] == "lin") == q]) for q in (True, False)), "| N < p", sum(m["N"] < m["p"] for m in M), "| none detectable", sum(not any(t["seen"] for t in m["terms"]) for m in M), "| all", sum(all(t["seen"] for t in m["terms"]) for m in M))
    if sys.argv[1] == "save": B = [draw(s) for s in TEST]; np.savez_compressed(sys.argv[2], **{f"{D['meta']['seed']}_{k}": D[k] for D in B for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); json.dump([dict(D["meta"], truth=D["truth"], sha256=digest(D)) for D in B], open(sys.argv[2] + "_truths.json", "w"))
