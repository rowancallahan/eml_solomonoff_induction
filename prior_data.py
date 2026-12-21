"""Training tasks for the neural first guess, drawn ONLY from graph-v2's prior (never from a benchmark). Seeds >= 10^9: disjoint from DEV (< 900,000), VAL (900,000-909,999), holdout.
Tree: prefix code of graph_eml.bits (leaf x_j 1/2 in total, '1' 1/4, op 2^-BITS, normalised; free constant 3/4, small rational 1/4), kept if depth <= 4 and <= 12 nodes.
K ~ Geometric(1/2) (1..4), top = exp with odds 2^-2; free constants +- logU(.1, 10); b ~ +- logU(.3, 3) x sd; x: a random box per input (positive 3/4 of the time); N, SNR, noise random."""
import os, sys, json, pickle, hashlib, itertools, subprocess, numpy as np
from fractions import Fraction
import graph_eml as G
S, OPS = 4, list(G.BITS); PO = np.array([.5, .25] + [2. ** -G.BITS[o] for o in OPS]); PO /= PO.sum(); BASE = 10 ** 9
RAT = [Fraction(r) for r in ("2", "3", "1/2", "-1", "-2", "1/3", "3/2")]; PR = 2. ** -np.array([G.rat_bits(r) for r in RAT]); PR /= PR.sum()
_b = subprocess.run(["git", "show", "origin/holdout:data/holdout/manifest.json"], capture_output=True, check=True).stdout
assert hashlib.sha256(_b).hexdigest().startswith("f88a9b1d"); HSEED = {d["seed"] for d in json.loads(_b)["datasets"]}; assert max(HSEED) < BASE

def tree(rng, p, d=4):  # None: deeper than d
    k = rng.choice(len(PO), p=PO)
    if k < 2: return ("x", int(rng.integers(p))) if k == 0 else ("1",)
    if d == 0: return None
    o = OPS[k - 2]; c = [tree(rng, p, d - 1) for _ in range(2 if o in G.B else 1)]
    return None if None in c else (o, *c, *([RAT[rng.choice(len(RAT), p=PR)]] if o in ("sc", "sh") and rng.random() < .25 else []))

def strip(e):  # affine class of a root: a + b * root absorbs outer c*, c+, neg
    while e[0] in ("sc", "sh", "neg"): e = e[1]
    return G.canon(e)
def depth(e): return 1 + max(map(depth, G.kids(e))) if G.kids(e) else 0

PF, CF = np.random.default_rng(0).uniform(.5, 3, (48, S)), np.array([.7, 1.3, .4, 1.9, .9, 1.6, .5, 2.2, 1.1, .8, 1.7, .6])
REP = pickle.load(open("net_rep.pkl", "rb")) if os.path.exists("net_rep.pkl") else {}
def fk(e): v = G.ev(e, PF, iter(CF)); return G.fkey(v) if np.abs(v - v.mean()).max() < 4 * v.std() else None  # spiky columns (one point dominates) all look alike: no class
def rep(e): e = G.canon(G.skel(e)); k = fk(e); return REP.get(k, e)  # skeleton -> the cheapest one with the same column up to a + b * column at fixed constants
def table(n=400000):  # one fixed table for every process: level-1 grammar on 3 slots + n prior trees, cheapest first
    rng = np.random.default_rng(BASE - 1); T = {G.canon(G.skel(e)) for e in G.grammar(range(3), 1)} | {G.canon(G.skel(e)) for _ in range(n) if (e := tree(rng, 3)) and len(G.nodes(e)) <= 12 and G.xvars(e)}; R = {}
    for e in sorted(T, key=lambda e: (len(G.xvars(e)), G.bits([e], 1), repr(e))):
        if (k := fk(e)): R.setdefault(k, e)
    pickle.dump(R, open("net_rep.pkl", "wb")); print("rep table", len(T), "->", len(R))
DP = np.array([.25, .25, .2, .15, .15])  # depth strata: the prior conditioned on a drawn depth (unconditioned, 56% of the roots are leaves)

def root(rng, p, X):  # -> (stripped canonical tree, standardised column) from the prior given its depth, conditioned on a finite, non-constant, non-spiky column
    d = rng.choice(5, p=DP)
    while True:
        e = tree(rng, p, d)
        if e is None or depth(e) != d or len(G.nodes(e)) > 12 or not G.xvars(e): continue
        e = strip(e); n = G.nth(e)  # (stripping may lower the depth)
        th = rng.choice([-1, 1], n) * np.exp(rng.uniform(np.log(.1), np.log(10), n)); v = G.ev(e, X, iter(th))
        if np.isfinite(v).all() and np.abs(v).max() < 1e6 and v.std() > 1e-3 * np.abs(v).max() and np.abs(v - v.mean()).max() < 8 * v.std(): return e, (v - v.mean()) / v.std()

def inputs(rng, N, p):
    lo = np.where(rng.random(p) < .75, np.exp(rng.uniform(np.log(.05), np.log(3), p)), rng.uniform(-3, 0, p)); hi = lo + np.exp(rng.uniform(0, np.log(10), p))
    return rng.uniform(lo, hi, (N, p)) if rng.random() < .8 else lo + (hi - lo) * np.clip(rng.normal(.5, .2, (N, p)), 0, 1)

def task(seed):  # -> X (N, p), y, noise, top, [root trees]
    assert seed >= BASE and seed not in HSEED; rng = np.random.default_rng(seed); p, N = int(rng.integers(1, S + 1)), int(np.exp(rng.uniform(np.log(50), np.log(1000)))); X = inputs(rng, N, p)
    K = min(int(rng.geometric(.5)), 4); R = [root(rng, p, X) for _ in range(K)]; top = int(rng.random() < .2)
    eta = sum(rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(.3), np.log(3))) * v for _, v in R); eta = eta / max(eta.std(), 1e-6)
    noise = str(rng.choice(["normal", "normal", "lognormal", "poisson"])); snr = np.exp(rng.uniform(np.log(2), np.log(100)))
    mu = np.exp(eta * rng.uniform(.3, 1.5)) if top else eta + rng.uniform(-3, 3); mu = mu if noise == "normal" or top else mu - min(mu.min(), 0) + rng.uniform(.1, 1); mu = mu * np.exp(rng.uniform(-2, 3))
    if noise == "poisson": mu = mu * snr ** 2 * mu.mean() / mu.var(); mu = mu * min(1, 1e5 / mu.max())
    y = mu + mu.std() / snr * rng.standard_normal(N) if noise == "normal" else mu * np.exp(mu.std() / mu.mean() / snr * rng.standard_normal(N)) if noise == "lognormal" else rng.poisson(mu).astype(float)
    return X, y, noise, top, [e for e, _ in R]

TAU = [(i,) for i in range(S)] + [(i, j) for i in range(S) for j in range(S) if i != j] + [(i, j, k) for i in range(S) for j in range(S) for k in range(S) if len({i, j, k}) == 3]; TIX = {t: i for i, t in enumerate(TAU)}
def ren(e, m): return ("x", m[e[1]]) if e[0] == "x" else (e[0], *[ren(c, m) if isinstance(c, tuple) else c for c in e[1:]])
def order(e): return list(dict.fromkeys(n[1] for q in G.nodes(e) if (n := G.sub(e, q))[0] == "x"))
def shape(e):  # (inputs that cancel, x2 - x2, disappear in the representative)  root -> (shape over x1.. in a canonical slot order, slots): the assignment with the smallest repr
    vs = sorted(G.xvars(e))
    if len(vs) > 3: return None, None
    r = ren(rep(ren(e, {v: i for i, v in enumerate(vs)})), dict(enumerate(vs))); vs = sorted(G.xvars(r)); e = r; C = [(rep(ren(e, dict(zip(t, range(len(t)))))), t) for t in itertools.permutations(vs)]; return min(C, key=lambda c: repr(c[0]))

NOISES = ("normal", "lognormal", "poisson"); M = 128  # points per task shown to the net
def points(X, y):  # permutation-invariant input: rows (asinh x, standardised x, standardised y, standardised ln y) for <= M points, 4 slots (absent: 0); globals
    z = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-12); n, p = X.shape; P = np.zeros((M, 2 * S + 3), "f4"); m = min(n, M); pos = (y > 0).mean() > .5
    l = np.log(np.where(y > 0, y, np.abs(y).max() * 1e-6)) if pos else 0 * y; P[:m, :p], P[:m, S:S + p] = np.arcsinh(X)[:m], z(X)[:m]; P[:m, 2 * S], P[:m, 2 * S + 1], P[:m, -1] = np.clip(z(y)[:m], -8, 8), np.clip(z(l)[:m], -8, 8), 1
    return P, np.r_[np.arange(S) < p, pos, np.log(n) / 7, np.std(l) if pos else 0].astype("f4")
def one(seed): X, y, nz, top, R = task(seed); P, g = points(X, y); return P, np.r_[g, [nz == k for k in NOISES]].astype("f4"), top, [shape(e) for e in R], max(map(depth, R))

if __name__ == "__main__":  # python prior_data.py N FILE [START]: tasks -> npz; the vocabulary (shapes.json) is the most frequent shapes of the first call
    from multiprocessing import Pool; from collections import Counter
    if not REP: table(); os.execv(sys.executable, [sys.executable, *sys.argv])
    n, f, a = int(sys.argv[1]), sys.argv[2], int((sys.argv + [0])[3])
    with Pool(4) as po: T = po.map(one, range(BASE + a, BASE + a + n), 200)
    if not os.path.exists("net_shapes.pkl"): C = Counter(s for t in T for s, _ in t[3]); C.pop(None, None); pickle.dump([s for s, c in C.most_common(1000) if c >= 3], open("net_shapes.pkl", "wb"))
    V = {s: i for i, s in enumerate(pickle.load(open("net_shapes.pkl", "rb")))}; L = -np.ones((n, 4, 2), int)
    for i, t in enumerate(T):
        for k, (s, v) in enumerate(t[3]): L[i, k] = (V[s], TIX[v]) if s in V else (-2, 0)
    np.savez(f, P=np.array([t[0] for t in T], "f2"), g=np.array([t[1] for t in T]), top=[t[2] for t in T], depth=[t[4] for t in T], L=L); q = L[..., 0][L[..., 0] != -1]; print(n, "tasks", len(V), "shapes, roots in vocabulary", np.mean(q >= 0))
