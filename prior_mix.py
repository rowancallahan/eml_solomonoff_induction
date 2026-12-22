"""Priors for notes/prior_mix.md. python prior_mix.py split = the bits by which the truth loses in results/rand_diag.jsonl, by price."""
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
        T = [m.polish(m.state(t, [(e, None) for e in S])) for t, S in enc]; R[n] = dict(states=a, map=(r["st"].top, r["st"].trees), secs=r["secs"], truth=[((s.top, s.trees), s.lev, s.v) for s in T if np.isfinite(s.lev)])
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
def kraft():
    """Every prior sums to <= 1. (1) Symbol codes, fixed or learned: from any counts, the probabilities of the next symbol sum to 1. (2) Whole priors: the sum over ALL graphs with <= 2 roots of <= 3 symbols each (p = 1) stays <= 1."""
    rng = np.random.default_rng(0); Z = np.zeros((1, 4))
    for f in (gram(W0), gram(LEAF), gram(2 * W0), dirich(2), dirich(10)):
        for _ in range(20): c = rng.integers(0, 9, (1, len(SY))).astype(float); s = sum(2. ** (f(np.c_[c + e, Z]) - f(np.c_[c, Z])) for e in np.eye(len(SY)))[0]; assert abs(s - 1) < 1e-9, s
    T = {1: [("x", 0), ("1",)]}; un = [*G.U, "sc", "sh"]
    for n in (2, 3): T[n] = list({G.canon((u, a)) for u in un for a in T[n - 1]} | {G.canon((o, a, b)) for o in G.B for i in range(1, n - 1) for a in T[i] for b in T[n - 1 - i]})
    A = sorted((t for n in T for t in T[n]), key=repr); S = [(), *[(a,) for a in A], *[(a, b) for i, a in enumerate(A) for b in A[i:]]]; F = np.array([feat(t, x, 1) for x in S for t in (0, 1)])
    for k, f in P.items(): m = (2. ** f(F)).sum(); print(f"{k}: mass of the {len(F)} smallest graphs {m:.3f}"); assert m <= 1
def rescore(d="", *names):
    """Every prior on the saved states of the DEV runs: recovered draws, against v2. 'cache': states v2 scored; '+truth': the truth's states added (what a perfect search would see)."""
    import glob; R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(d + "/*.pkl"))]; ck = {}; res = {}
    for i, r in enumerate(R):
        s = r["meta"]["seed"]; D0 = None
        for n, q in r["runs"].items():
            q["k"] = list(q["states"]); q["n0"] = len(q["k"]); L = [q["states"][k] for k in q["k"]] + [(l, v) for _, l, v in q["truth"]]; q["k"] += [k for k, _, _ in q["truth"]]
            q["lev"], q["v"] = np.array([l for l, _ in L]), [v for _, v in L]; q["F"] = np.array([feat(*k, r["meta"]["p"]) for k in q["k"]]); q["fresh"] = np.array([k not in q["states"] for k in q["k"][q["n0"]:]], bool)
        def ok(n, j):
            nonlocal D0; q = r["runs"][n]; k = q["k"][j]
            if (s, n, k) not in ck:
                D0 = D0 or draw_dev(s); st = G.State(*k, 0., 0., q["v"][j]); o, _ = BU.check(dict(st=st, m=G.Model(D0["X"], D0["y"], n)), D0["Xt"], D0["ft"], 1e-6); ck[s, n, k] = o and (r["meta"]["fam"] == "law" or len(k[1]) <= BR.nroots(D0["terms"], k[0]))
            return ck[s, n, k]
        for nm, f in P.items():
            for full in (0, 1):
                b = {}
                for n, q in r["runs"].items(): m = np.r_[np.ones(q["n0"], bool), q["fresh"] & bool(full)]; lp = np.where(m, q["lev"] + G.LN2 * f(q["F"]), -np.inf); b[n] = (logsumexp(lp), int(np.argmax(lp)))
                n = max(b, key=lambda n: b[n][0]); res.setdefault((nm, full), []).append(ok(n, b[n][1]))
    fam = np.array([r["meta"]["fam"] for r in R]); base = {f: np.array(res["v2", f]) for f in (0, 1)}; print(f"n = {len(R)}: " + ", ".join(f"{f} {sum(fam == f)}" for f in BR.FUNC)); print("| prior | cache | gained | lost | +truth | gained | lost | " + " | ".join(BR.FUNC) + " |\n|" + "---|" * 13)
    for nm in P:
        a, c = (np.array(res[nm, f]) for f in (0, 1)); print(f"| {nm} | {a.sum()} | {(a & ~base[0]).sum()} | {(~a & base[0]).sum()} | {c.sum()} | {(c & ~base[1]).sum()} | {(~c & base[1]).sum()} | " + " | ".join(str(c[fam == f].sum()) for f in BR.FUNC) + " |")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
