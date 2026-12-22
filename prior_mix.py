"""Priors for notes/prior_mix.md. usage: python prior_mix.py split | pairs | kraft | dump SEED OUT.pkl | rescore DIR [ROWS.jsonl] | ceiling DIR SEED STEPS
split, pairs: results/rand_diag.jsonl only. dump: one v2 run on a DEV draw, every scored state saved. rescore, ceiling: other priors on those states (no new search). kraft: every prior sums to <= 1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, pickle, collections, types, numpy as np
import graph_eml as G, rand_diag as D, bench_rand as BR, bench_unified as BU
from scipy.special import gammaln, logsumexp
PRICE = ("LZ", "op", "leaf", "const", "ptr", "roots")
def price(top, trees, p):  # bits of the v2 prior by price; the sum is the model's own number
    seen, c = set(), collections.Counter()
    def b(e):
        c["LZ"] += G.LZ
        if e[0] in ("x", "1"): c["leaf"] += 1 + np.log2(p) if e[0] == "x" else 2.; return
        if e in seen: c["ptr"] += 1 + np.log2(len(seen)); return
        if not G.nth(e): seen.add(e)
        c["op"] += G.BITS[e[0]]; c["const"] += 0 if e[0] not in ("sc", "sh") else G.CF if len(e) == 2 else G.CR + G.rat_bits(e[2]); [b(k) for k in G.kids(e)]
    [b(e) for e in trees]; t = -G.Model.lprior(types.SimpleNamespace(p=p), top, trees) / G.LN2; c["roots"] = t - sum(c.values()); return np.array([c[k] for k in PRICE])
def split():
    R = [json.loads(l) for l in open("results/rand_diag.jsonl")]; R = [r for r in R if r["cls"] in ("prior", "likelihood")]
    for r in R:
        a, b = (price(*(lambda t, T: (t, tuple(sorted(T, key=repr))))(*D.parse(r[k])), r["p"]) for k in ("truth_key", "rule_key")); r["d"] = a - b
        assert abs(r["d"].sum() - r["D"]["bits"]) < .11, r
    print("| family | class | n | lev gain (nats, median) | need (bits, median) | " + " | ".join(PRICE) + " (mean) |\n|" + "---|" * 11)
    for c in ("prior", "likelihood"):
        for f in ("lin_odd", "rational", "law", "mult_log", "periodic", "all"):
            S = [r for r in R if r["cls"] == c and f in (r["fam"], "all")]; m = np.mean([r["d"] for r in S], 0)
            print(f"| {f} | {c} | {len(S)} | {np.median([r['D']['lev'] for r in S]):.1f} | {np.median([-r['d_lp'] / G.LN2 for r in S]):.1f} | " + " | ".join(f"{v:.1f}" for v in m) + " |")
    dl = np.array([r["D"]["lev"] for r in R if r["cls"] == "prior"]) / G.LN2; d = np.array([r["d"] for r in R if r["cls"] == "prior"]); fam = [r["fam"] for r in R if r["cls"] == "prior"]
    for k, nm in [((0,), "LZ x s"), ((1,), "op x s"), ((0, 1), "LZ and op x s"), ((5,), "roots x s"), ((0, 1, 2, 3, 4, 5), "all bits x s")]:  # truth beats the old MAP (necessary, not sufficient)
        print(nm, {s: int((dl > d @ np.where(np.isin(range(6), k), s, 1.)).sum()) for s in (.9, .75, .5, .25, 0)})
    print("prior misses with d_lp > -1 bit / -2 / -3 / -5:", [int((d.sum(1) - dl < t).sum()) for t in (1, 2, 3, 5)], "of", len(dl))
def draw_dev(seed): return BR.draw(seed, BR.FUNC[seed % 6])  # DEV: seeds 2,000-2,999, family = seed mod 6 (balanced); negative binomial draws left out (v2 runs out of budget on most)
def dump(seed, out):  # one v2 run (both noises of the domain rule): every cached state with its evidence, and the truth's states
    assert 2000 <= int(seed) < 3000; d = draw_dev(int(seed)); nf = d["meta"]["noise_family"]; X, y = d["X"], d["y"]; n0 = BR.FIT[nf]; R = {}
    if nf.startswith("nb"): return print("nb")
    enc = [(t, tuple(sorted(map(G.canon, T), key=repr))) for t, T in D.truths(d["terms"], d["meta"]["fam"])]; M2 = G.Model(d["Xt"], d["ft"]); enc = [(t, T) for t, T in enc if D.exact(M2, t, T)[0] < 1e-6]
    for n in [n0] + [m for m in ("normal", "lognormal") if m != n0 and n0 != "poisson" and y.min() > 0]:
        r = BU.fit1(X, y, n, seed=int(seed)); m = r["m"]; g = lambda: {(s.top, s.trees): (s.lev, s.v) for s in m.cache.values() if np.isfinite(s.lev)}; a = g()
        rep = lambda e: e if G.nth(e) else m.rep.get(G.fkey(G.ev(e, m.Pf, None)), e)  # v2 keeps one tree per affine class
        T = [m.polish(s) for t, S in enc if np.isfinite((s := m.state(t, [(rep(e), None) for e in S])).lev)]; R[n] = dict(states=a, map=(r["st"].top, r["st"].trees), secs=r["secs"], truth=[((s.top, s.trees), s.lev, s.v) for s in T if np.isfinite(s.lev)])
    pickle.dump(dict(meta=d["meta"], truth=d["truth"], terms=d["terms"], runs=R), open(out, "wb"))
SY = [*G.BITS, "x", "1", "ptr"]; IX = {k: i for i, k in enumerate(SY)}; W0 = np.array([*G.BITS.values(), 1, 2, 1.])  # v2: P(symbol) = 2^-(W0 + LZ); a pointer then names its target, x its input, a constant its value
def feat(top, trees, p):  # (symbol counts, bits no variant changes, linear graph?)
    seen, n, e0 = set(), np.zeros(len(SY)), [0.]
    def b(e):
        if e in seen: n[IX["ptr"]] += 1; e0[0] += np.log2(len(seen)); return
        n[IX[e[0]]] += 1
        if e[0] in ("x", "1"): e0[0] += np.log2(p) * (e[0] == "x"); return
        if not G.nth(e): seen.add(e)
        e0[0] += 0 if e[0] not in ("sc", "sh") else G.CF if len(e) == 2 else G.CR + G.rat_bits(e[2]); [b(k) for k in G.kids(e)]
    [b(e) for e in trees]; K = len(trees); m = [trees.count(e) for e in set(trees)]
    return np.r_[n, e0[0] + K + 1 + 2 * top + np.log2(1.25) - (gammaln(K + 1) - sum(gammaln(k + 1) for k in m)) / G.LN2, float(not top and all(e[0] == "x" for e in trees)), sum(e[0] == "x" for e in trees), K]
C, E0, LIN, KX, KK = lambda F: F[:, :-4], lambda F: F[:, -4], lambda F: F[:, -3] > 0, lambda F: F[:, -2], lambda F: F[:, -1]
norm = lambda w: w + np.log2((2. ** -w).sum())  # weights -> bits of a complete symbol code (Kraft sum 1)
def wt(**k): w = W0.copy(); w[[IX[a] for a in k]] = list(k.values()); return w
gram = lambda w: lambda F: -(C(F) @ norm(w) + E0(F))  # log2 prior of a grammar with fixed symbol prices
mix = lambda *L: lambda F: np.logaddexp2.reduce([l(F) for l in L]) - np.log2(len(L))
lin = lambda F: np.where(LIN(F), -E0(F), -np.inf)  # every root a leaf: only the inputs' names and the root count are paid
def dirich(A, w=W0):  # symbol frequencies ~ Dirichlet(A q), integrated out over the whole graph
    q = A * 2. ** -norm(w); return lambda F: (gammaln(A) - gammaln(A + C(F).sum(1)) + (gammaln(C(F) + q) - gammaln(q)).sum(1)) / G.LN2 - E0(F)
def split_root(w=W0, r=.5):  # a root is a leaf with probability r, else a compound tree (first symbol not x)
    n = norm(w); c = -np.log2(r) - n[IX["x"]]; d = -np.log2(1 - r) + np.log2(1 - 2. ** -n[IX["x"]]); return lambda F: gram(w)(F) - KX(F) * c - (KK(F) - KX(F)) * d
LEAF = wt(x=-1)  # leaves 4 times as likely as in v2 (2 against .5): about a third of all symbols
P = {"v2": gram(W0), "A1 lin + v2": mix(lin, gram(W0)), "A2 lin + leafy": mix(lin, gram(LEAF)), "A3 v2 + leafy": mix(gram(W0), gram(LEAF)), "A4 root: leaf 1/2": split_root(), "A5 lin + leafy + v2": mix(lin, gram(LEAF), gram(W0)),
     **{f"B Dirichlet {a}": dirich(a) for a in (2, 5, 10, 20, 50)}, "D leafy x=2": gram(LEAF), "D leafy x=1": gram(wt(x=0)), "D leafy x=4": gram(wt(x=-2)),
     **{f"C one price t={t}": gram(t * W0) for t in (.5, 1.5, 2, 3)}, "C t in .5,1,2": mix(*[gram(t * W0) for t in (.5, 1, 2)]), "C t in 1,2,3": mix(*[gram(t * W0) for t in (1, 2, 3)])}
# One rule for all symbol prices: weight = c * (EML nodes of its circuit) + the cost of the fixed constants in it; the weights are then normalised (norm), so the Kraft sum is 1 for every c.
# A constant costs its rational code relative to 1: units +-1, +-i cost 0, 2: 1.17, 3: 2, 1/2: 2 bits. Sums, weights c *, shifts c +, inputs, 1 and pointers have 0 nodes; names of inputs / targets and free constants are paid as before.
NODES = dict(add=0, sub=0, neg=0, sc=0, sh=0, x=0, ptr=0, eml=1, exp=1, ln=1, sin=1, cos=1, sq=2, cube=2, sqrt=2, inv=2, mul=3, div=3) | {"1": 0}; FIXED = dict(sq=2, cube=3, sqrt=G.Fraction(1, 2))
def nodes_w(c): return np.array([c * NODES[k] + (G.rat_bits(FIXED[k]) - G.rat_bits(1) if k in FIXED else 0) for k in SY])
def nodeprice(d):
    """The EML-node prices for several c on the saved DEV states, against v2 (c = 1: number of nodes ~ Geometric(1/2), the same rule as the number of roots)."""
    for c in (0, .5, 1, 1.5, 2, 3): P[f"nodes c={c}"] = gram(nodes_w(c)); assert abs((2. ** -norm(nodes_w(c))).sum() - 1) < 1e-12; print(c, " ".join(f"{k} {v:.1f}" for k, v in zip(SY, norm(nodes_w(c)))))
    [P.pop(k) for k in list(P) if k != "v2" and not k.startswith("nodes")]; rescore(d)
def kraft():
    """Every prior sums to <= 1. (1) Symbol codes, fixed or learned: from any counts, the probabilities of the next symbol sum to 1. (2) Whole priors: the sum over ALL graphs with <= 2 roots of <= 3 symbols each (p = 1) stays <= 1."""
    rng = np.random.default_rng(0); Z = np.zeros((1, 4))
    for f in (gram(W0), gram(LEAF), gram(2 * W0), dirich(2), dirich(10)):
        for _ in range(20): c = rng.integers(0, 9, (1, len(SY))).astype(float); s = sum(2. ** (f(np.c_[c + e, Z]) - f(np.c_[c, Z])) for e in np.eye(len(SY)))[0]; assert abs(s - 1) < 1e-9, s
    T = {1: [("x", 0), ("1",)]}; un = [*G.U, "sc", "sh"]
    for n in (2, 3): T[n] = list({G.canon((u, a)) for u in un for a in T[n - 1]} | {G.canon((o, a, b)) for o in G.B for i in range(1, n - 1) for a in T[i] for b in T[n - 1 - i]})
    A = sorted((t for n in T for t in T[n]), key=repr); S = [(), *[(a,) for a in A], *[(a, b) for i, a in enumerate(A) for b in A[i:]]]; F = np.array([feat(t, x, 1) for x in S for t in (0, 1)])
    for k, f in P.items(): m = (2. ** f(F)).sum(); print(f"{k}: mass of the {len(F)} smallest graphs {m:.3f}"); assert m <= 1
def pairs(steps=3000):
    """Truth against v2's old MAP on the 45 prior misses of results/rand_diag.jsonl: how many each prior flips. Necessary, not sufficient: other graphs may win, and nothing here counts lost draws. any = hill climbing on all 19 prices."""
    R = [r for r in map(json.loads, open("results/rand_diag.jsonl")) if r["cls"] == "prior"]; F = [np.array([feat(t, tuple(sorted(T, key=repr)), r["p"]) for r in R for t, T in [D.parse(r[k])]]) for k in ("truth_key", "rule_key")]
    lev = np.array([r["D"]["lev"] for r in R]) / G.LN2; fam = np.array([r["fam"] for r in R]); win = lambda f: lev + f(F[0]) - f(F[1]) > 0
    for nm, f in P.items(): w = win(f); print(f"| {nm} | {w.sum()} | " + " | ".join(f"{w[fam == k].sum()}/{(fam == k).sum()}" for k in BR.FUNC) + f" | {np.median(f(F[0]) - f(F[1]) - P['v2'](F[0]) + P['v2'](F[1])):+.1f} |")
    for lim in (1, 2, 4):
        out = []
        for s in range(3):
            rng = np.random.default_rng(s); w, c = W0.copy(), 0
            for _ in range(steps): w2 = np.clip(w + rng.normal(0, lim / 3, len(w)) * (rng.random(len(w)) < .3), W0 - lim, W0 + lim); c2 = win(gram(w2)).sum(); w, c = (w2, c2) if c2 >= c else (w, c)
            out.append(int(c))
        print(f"any prices within {lim} bits of v2's: at most {out} of {len(R)} flipped (3 climbs)")
class Saved:  # the saved DEV runs: MAP and recovery under any prior
    def __init__(z, d, fams=BR.FUNC):
        import glob; z.R = [r for f in sorted(glob.glob(d + "/*.pkl")) if (r := pickle.load(open(f, "rb")))["meta"]["fam"] in fams]; z.ck = {}; z.fam = np.array([r["meta"]["fam"] for r in z.R])
        for r in z.R:
            for q in r["runs"].values():
                T = [t for t in q["truth"] if t[0] not in q["states"]]; q["k"] = [*q["states"], *[k for k, _, _ in T]]; L = [*q["states"].values(), *[(l, v) for _, l, v in T]]
                q["lev"], q["v"], q["new"], q["F"] = np.array([l for l, _ in L]), [v for _, v in L], np.arange(len(L)) >= len(q["states"]), np.array([feat(*k, r["meta"]["p"]) for k in q["k"]])
    def ok(z, i, n, j):  # strict recovery of bench_rand
        r = z.R[i]; q = r["runs"][n]; k = q["k"][j]
        if (i, n, j) not in z.ck:
            D0 = z.__dict__.setdefault("D0", {}); D0[i] = D0.get(i) or draw_dev(r["meta"]["seed"]); d = D0[i]; o, _ = BU.check(dict(st=G.State(*k, 0., 0., q["v"][j]), m=G.Model(d["X"], d["y"], n)), d["Xt"], d["ft"], 1e-6)
            z.ck[i, n, j] = bool(o and (r["meta"]["fam"] == "law" or len(k[1]) <= BR.nroots(d["terms"], k[0])))
        return z.ck[i, n, j]
    def __call__(z, f, full):  # full: the truth's own states count as found
        out = []
        for i, r in enumerate(z.R):
            b = {n: (logsumexp(lp), int(np.argmax(lp))) for n, q in r["runs"].items() for lp in [np.where(q["new"] & (not full), -np.inf, q["lev"] + G.LN2 * f(q["F"]))]}; n = max(b, key=lambda n: b[n][0]); out.append(z.ok(i, n, b[n][1]))
        return np.array(out)
def rescore(d, rows=None):
    """Every prior on the saved states of the DEV runs: recovered draws, against v2. cache: states v2 scored; + truth: the truth's states added (what a perfect search could see)."""
    z = Saved(d); base = [z(P["v2"], f) for f in (0, 1)]; print(f"n = {len(z.R)}: " + ", ".join(f"{f} {sum(z.fam == f)}" for f in BR.FUNC)); print("| prior | cache | gained | lost | + truth | gained | lost | " + " | ".join(BR.FUNC) + " |\n|" + "---|" * 13)
    out = [dict(r["meta"], truth=r["truth"], cache={}, plus_truth={}) for r in z.R]
    for nm, f in P.items():
        a, c = z(f, 0), z(f, 1); [(o["cache"].update({nm: bool(u)}), o["plus_truth"].update({nm: bool(v)})) for o, u, v in zip(out, a, c)]; g = lambda x, y: f"{x.sum()} | {(x & ~y).sum()} | {(~x & y).sum()}"; print(f"| {nm} | {g(a, base[0])} | {g(c, base[1])} | " + " | ".join(str(c[z.fam == f].sum()) for f in BR.FUNC) + " |", flush=True)
    if rows: open(rows, "w").writelines(json.dumps(o, default=lambda v: v.item()) + "\n" for o in out)
def ceiling(d, seed=0, steps=400):
    """How far ANY fixed symbol prices can go: hill climbing on all 19 prices (Kraft renormalised) for the number of recovered draws, on one random half; the other half is the honest number."""
    z = Saved(d); rng = np.random.default_rng(int(seed)); h = rng.permutation(len(z.R)) % 2 == 0; w = W0.copy(); s0 = s = z(gram(w), 1)
    for _ in range(int(steps)): w2 = w + rng.normal(0, 1, len(w)) * (rng.random(len(w)) < .3); s2 = z(gram(w2), 1); w, s = (w2, s2) if s2[h].sum() >= s[h].sum() else (w, s)
    print(f"seed {seed}: trained half {s0[h].sum()} -> {s[h].sum()} of {h.sum()}; other half {s0[~h].sum()} -> {s[~h].sum()} of {(~h).sum()}; prices " + " ".join(f"{k} {v:.1f}" for k, v in zip(SY, norm(w))))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
