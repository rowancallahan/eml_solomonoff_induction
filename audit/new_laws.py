"""Fair test: new random laws + b x1 (plan: notes/new_law_test_plan.md).  Written without looking at any method's output on these laws; no method's prior or proposals are used.
law    random unary-binary tree, uniform over shapes with 2-5 operators; unary exp log sqrt square sin cos, binary + - * /; leaf = constant (prob .25, log-uniform .3-3) or one of p = 1-4 inputs
data   y = law + b x1 + noise: N = 300, inputs uniform on (.5, 5); sd(b x1) = sd(law) on the box; noise sd = 5% of the law's rms (as in fair_term); extrapolation: all inputs on (5, 7.5)
draw(seed) tries trees until one passes `reason`, which sees only the noiseless law.  build(seeds) also skips a law that repeats an earlier one of the block, so always build the whole block.
usage: python new_laws.py known  (rewrites new_laws_known.json; in the grid-linear checkout) | debug  (860,000-860,049: distributions) | save FILE  (the real block; needs FINAL_MODEL_APPROVED=yes)"""
import sys, os, json, re, hashlib, itertools, collections, functools, multiprocessing, numpy as np, sympy as sp
from scipy.optimize import least_squares
H = os.path.dirname(os.path.abspath(__file__)); DEBUG, FINAL = range(860_000, 860_050), range(850_000, 850_360); SALT = 20261222; LO, HI, HE, N = .5, 5., 7.5, 300
UN = dict(exp=np.exp, log=np.log, sqrt=np.sqrt, square=np.square, sin=np.sin, cos=np.cos); BI = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}; INV = {("exp", "log"), ("log", "exp"), ("sqrt", "square"), ("square", "sqrt")}
T = functools.cache(lambda n: 1 if n == 0 else T(n - 1) + sum(T(i) * T(n - 1 - i) for i in range(n)))  # number of shapes with n operators
def tree(rng, n, p):
    if n == 0: return float(f"{np.exp(rng.uniform(np.log(.3), np.log(3))):.3g}") if rng.random() < .25 else int(rng.integers(p))  # float = constant, int = input
    w = np.array([T(n - 1)] + [T(i) * T(n - 1 - i) for i in range(n)], float); i = rng.choice(n + 1, p=w / w.sum())
    if i == 0: return (str(rng.choice(list(UN))), tree(rng, n - 1, p))
    return (str(rng.choice(list(BI))), tree(rng, i - 1, p), tree(rng, n - i, p))
def sub(t): yield t; yield from (s for a in t[1:] for s in sub(a)) if isinstance(t, tuple) else ()
def value(t, X): return X[:, t] if isinstance(t, int) else np.full(len(X), t) if isinstance(t, float) else (UN | BI)[t[0]](*[value(a, X) for a in t[1:]])
def text(t): return f"x{t + 1}" if isinstance(t, int) else repr(t) if isinstance(t, float) else f"{t[0]}({text(t[1])})" if len(t) == 2 else f"({text(t[1])} {t[0]} {text(t[2])})"
depth = lambda t: 1 + max(map(depth, t[1:])) if isinstance(t, tuple) else 0
def sym(s): return sp.sympify(s, locals={f"x{j}": sp.Symbol(f"x{j}", positive=True) for j in range(1, 251)} | dict(square=lambda a: a ** 2))
C = sp.Symbol("c", positive=True)
def bare(e):  # constants removed: coefficients dropped, an additive or other constant -> c; integer and half powers stay
    if e.is_number: return C
    if e.is_Symbol: return e
    if e.is_Pow and e.exp.is_number: return bare(e.base) ** (e.exp if e.exp.is_Integer or (2 * e.exp).is_Integer else C)
    q = [bare(a) for a in e.args]
    if e.is_Mul: return sp.Mul(*[a for a in q if a != C])
    if e.is_Add: v = {a for a in q if a != C}; return sp.Add(*v, *[C] * (C in q))
    return e.func(*q)
def key(e):  # the same for laws that differ in constants, an outer a + b * and the order of the inputs
    e = bare(sp.expand_log(e)); e = e - C if e.is_Add and C in e.args else e; v = sorted(e.free_symbols - {C}, key=str)
    return min(str(e.xreplace(dict(zip(v, q)))) for q in itertools.permutations(sp.symbols(f"x1:{len(v) + 1}", positive=True)))
def uses(t):  # input occurrences of a tree, square counting twice and sqrt half; fewer in the simplified law = something cancels
    return 1. if isinstance(t, int) else 0. if isinstance(t, float) else {"square": 2., "sqrt": .5}.get(t[0], 1.) * sum(map(uses, t[1:]))
def uses_sym(e): return 1. if e.is_Symbol else abs(float(e.exp)) * uses_sym(e.base) if e.is_Pow and e.exp.is_number else sum(map(uses_sym, e.args), 0.)
def template(e):  # every number except a power or a leading -1 -> a free constant
    P = []
    def go(q):
        if q.is_number: P.append(sp.Symbol(f"k{len(P)}")); start.append(float(q)); return P[-1]
        if q.is_Pow and q.exp.is_Integer or q.is_Pow and q.exp.is_number and (2 * q.exp).is_Integer: return go(q.base) ** q.exp
        return q.func(*[a if a == -1 else go(a) for a in q.args]) if q.args else q
    start = []; return go(e), P, start
@functools.cache
def known(p):  # laws of all suites with p inputs: keys and functions of (constants, inputs)
    K = [sym(s) for s in json.load(open(f"{H}/new_laws_known.json"))]; K = [e for e in K if len(e.free_symbols) == p]; out = []
    for e in K: q, P, s = template(e); out.append((sp.lambdify([P, sorted(e.free_symbols, key=str)], q, "numpy"), np.array(s), str(e)))
    return {key(e) for e in K}, out
def refit(a):  # known law number n equals f after refitting its constants and an outer a + b *, for some order of the inputs
    n, X, f = a; p = X.shape[1]; g, s, _ = known(p)[1][n]
    for q in itertools.permutations(range(p)):
        def res(k):
            v = np.broadcast_to(g(k, X[:, q].T), f.shape).astype(float); v = v - v.mean(); d = v @ v; r = f - v * (f @ v / d) if np.isfinite(d) and d > 1e-20 else f; return np.where(np.isfinite(r), r, 1e3)
        for s0 in (s, np.ones(len(s)), *np.exp(np.random.default_rng(1).normal(0, 1, (4, len(s))))) if len(s) else (s,):
            with np.errstate(all="ignore"): r = least_squares(res, s0, max_nfev=200, ftol=1e-14, xtol=1e-14, gtol=1e-14, x_scale="jac").fun if len(s) and np.isfinite(res(s0)).all() else res(s0)
            if np.abs(r).max() < 1e-6: return True
    return False
def refits(X, f):  # name of the first known law that equals f; 4 processes, the answer does not depend on them
    i = np.random.default_rng(0).integers(0, len(X), 150); X, f = X[i], f[i]; f = (f - f.mean()) / f.std(); K = known(X.shape[1])[1]
    with multiprocessing.Pool(4) as q: hit = q.map(refit, [(n, X, f) for n in range(len(K))], chunksize=1)
    return next((K[n][2] for n in range(len(K)) if hit[n]), None)
def reason(t, p, X, Xe):  # why a law is refused, or None.  X, Xe: 20,000 points of the box / the extrapolation range, corners included
    S = list(sub(t)); ops = [s for s in S if isinstance(s, tuple)]
    if {s for s in S if isinstance(s, int)} != set(range(p)): return "input not used"
    if any(all(isinstance(a, float) for a in s[1:]) or len(s) == 2 and isinstance(s[1], tuple) and (s[0], s[1][0]) in INV or len(s) == 3 and s[1] == s[2] for s in ops): return "redundant"
    for Z in (X, Xe):
        with np.errstate(all="ignore"):
            f = value(t, Z)
            if not np.isfinite(f).all() or np.abs(f).max() > 1e6: return "not finite or > 1e6"
            for s in ops:  # no pole, no edge of the domain inside the range
                if s[0] in ("/", "log", "sqrt"): d = value(s[-1], Z); lo, hi = d.min(), d.max()
                if s[0] == "/" and not (lo > 1e-3 or hi < -1e-3) or s[0] in ("log", "sqrt") and not lo > 1e-3: return "pole or domain edge"
    f = value(t, X); sd = f.std()
    if sd < 1e-6 * (1 + np.abs(f).max()): return "constant"
    A = np.column_stack([np.ones(len(X)), X])
    if np.std(f - A @ np.linalg.lstsq(A, f, rcond=None)[0]) < .1 * sd: return "linear (R2 > .99)"
    if sd < .1 * np.sqrt(np.mean(f ** 2)): return "sd below twice the noise"
    for j in range(p):
        Z = X.copy(); Z[:, j] = np.random.default_rng(j).permutation(Z[:, j])
        if np.mean((value(t, Z) - f) ** 2) < .02 * sd ** 2: return "input without effect"  # less than 1% of the variance
    e = sym(text(t))
    if len(e.free_symbols) != p or uses_sym(e) < uses(t) - 1e-9: return "redundant"
    if any(q.free_symbols and (q / sp.Symbol("x1", positive=True)).is_number for q in sp.Add.make_args(e)): return "own term in x1"  # would merge with b x1
    b = float(f"{sd / X[:, 0].std():.6g}"); full = e + b * sp.Symbol("x1", positive=True); g = f + b * X[:, 0]  # what the methods see: law + b x1
    if key(e) in known(p)[0] or key(full) in known(p)[0] or refits(X, f) or refits(X, g): return "known law"
def draw(seed, seen=frozenset(), count=None):
    assert seed in DEBUG or seed in FINAL and os.environ.get("FINAL_MODEL_APPROVED") == "yes", "sealed until the owner has approved the final model"
    rng = np.random.default_rng([seed, SALT]); P, k = int(rng.integers(1, 5)), int(rng.integers(2, 6)); corners = lambda a, b: np.array(list(itertools.product((a, b), repeat=P)), float)
    X, Xe = (np.vstack([rng.uniform(a, b, (20_000, P)), corners(a, b)]) for a, b in ((LO, HI), (HI, HE)))
    for tries in range(1, 100_000):
        t = tree(rng, k, P); why = reason(t, P, X, Xe) if k >= P - 1 else "input not used"
        if why is None and key(sym(text(t))) in seen: why = "repeats an earlier draw"
        if count is not None: count[why or "accepted"] += 1
        if why is None: break
        if tries % 2000 == 0: P0 = P; k = int(rng.integers(max(2, P - 1), 6))  # a size with hardly any admissible tree: another size, same number of inputs
    f = value(t, X); b = f.std() / X[:, 0].std(); g = lambda Z: value(t, Z) + b * Z[:, 0]; sd = .05 * np.sqrt(np.mean(f ** 2))
    D = [rng.uniform(a, c, (n, P)) for a, c, n in ((LO, HI, N), (LO, HI, 2000), (HI, HE, 2000))]; F = [g(Z) for Z in D]; assert all(np.isfinite(v).all() for v in F)
    truth = f"{text(t)} + {float(b)!r}*x1"; h = sp.lambdify(sp.symbols(f"x1:{P + 1}", positive=True), sym(truth), "numpy"); assert np.allclose(h(*D[2].T), F[2], rtol=1e-9)
    return dict(X=D[0], y=F[0] + sd * rng.standard_normal(N), Xt=D[1], ft=F[1], Xe=D[2], fe=F[2], truth=truth, meta=dict(seed=seed, p=P, ops=sum(isinstance(s, tuple) for s in sub(t)), depth=depth(t), sd=float(sd), snr_law=float(f.std() / sd), snr=float(g(X).std() / sd), tries=tries, key=key(sym(text(t))), growth=float(np.abs(F[2]).max() / np.abs(F[1]).max()), kinds=[s[0] for s in sub(t) if isinstance(s, tuple)]))
def build(seeds, count=None):
    seen, out = set(), []
    for s in seeds: D = draw(s, seen, count); seen.add(D["meta"]["key"]); out.append(D)
    return out
def digest(D): return hashlib.sha256(b"".join(np.ascontiguousarray(D[k]).tobytes() for k in ("X", "y", "Xt", "ft", "Xe", "fe")) + D["truth"].encode()).hexdigest()
def save(f):  # draw the block once, in the pinned environment; every method reads this file
    v = tuple(m.__version__ for m in (np, sp, __import__("scipy"))); assert v == ("2.5.5", "1.14.0", "1.18.1"), v
    B = build(FINAL); np.savez_compressed(f, **{f"{D['meta']['seed']}_{k}": D[k] for D in B for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); json.dump([dict(D["meta"], truth=D["truth"], sha256=digest(D)) for D in B], open(f + "_truths.json", "w"))  # the truths stay with the grader until every method is done
def test():
    assert [T(n) for n in range(5)] == [1, 2, 6, 22, 90]; c = collections.Counter(re.sub(r"[a-z]+\(", "u(", re.sub(r"x\d|\d[\d.e-]*", "x", re.sub(r"[-+*/]", "o", text(tree(np.random.default_rng([i, 1]), 2, 1))))) for i in range(6000)); assert len(c) == 6 and min(c.values()) > 850, c
    k = lambda s: key(sym(s)); assert k("2*x1*x2 + 3") == k("x2*x1") and k("exp(-1.5*x2)*x1") == k("4*x2*exp(-x1)") and k("log(x1 + 2.0)") != k("log(x1)") and k("x1**2") != k("x1**3")
    X = np.random.default_rng(0).uniform(.5, 5, (500, 3)); assert refits(X, 7 + 2 * X[:, 0] * X[:, 2] / X[:, 1] ** 2) and refits(X[:, :1], 3 * X[:, 0] ** 2 / (2.5 + X[:, 0] ** 2)) and refits(X[:, :1], (2.36 + X[:, 0]) * (.382 + X[:, 0])) and not refits(X[:, :1], np.sin(np.exp(X[:, 0] / 4)) * X[:, 0])
if __name__ == "__main__" and sys.argv[1] == "known":
    import subprocess, truths as Q, bench_classic as BC, new_forms as NF, srbench as SR, data_papers as DP, bench_wide as BW, bench_odd as BO, bench_autofe as BA, bench_poisson as BP, rand_base as RB, audit_cells as A
    P = {(r[1], r[2].split("|")[0]): r[3] for r in A.rows() if r[1] in ("odd", "autofe", "poisson", "wide")}; width = lambda s, c: A.data(s, next(q for q in FULL if q[0] == s and q[1].split("|")[0] == c)[1], P[s, c])[0].shape[1]; FULL = {(r[1], r[2]) for r in A.rows() if r[1] in ("odd", "autofe", "poisson", "wide")}
    L = [("classic", c, 0, len(BC.T[c][2])) for c in BC.T] + [("new_forms", c, 0, len(NF.NEW[c][1])) for c in NF.NEW] + [("nguyen", f"nguyen{i}", 0, DP.gen(f"nguyen{i}")[0].shape[1]) for i in range(1, 13)] + [("srbench0", c, 0, SR.load(c, 0, 0)[0].shape[1]) for c in sorted(os.listdir(SR.RAW))]
    L += [(s, c, k, width(s, c)) for (s, c), k in P.items()] + [("random", r["suite"], r["seed"], r["p"]) for r in RB.subset()]; B = [(s, c, sym(str(Q.sym(s, c, k, p)))) for s, c, k, p in L]
    src = subprocess.run(["git", "show", "origin/breadth:breadth_eqs.py"], capture_output=True, text=True, check=True).stdout; ns = {"U": (.5, 3.)}; exec(src[src.index("EQ = {"):src.index("IDS = ")], ns); B += [("breadth", i, sym(e[1])) for i, e in ns["EQ"].items()]  # formula text only, no data
    D = {}; [D.setdefault((len(e.free_symbols), key(e)), str(e)) for s, c, e in B if 1 <= len(e.free_symbols) <= 4]; json.dump(sorted(set(D.values())), open(f"{H}/new_laws_known.json", "w"), indent=0); print(len(B), "laws of", dict(collections.Counter(s for s, *_ in B)), "->", len(D), "different forms with at most 4 inputs")
if __name__ == "__main__" and sys.argv[1] == "debug":
    test(); c = collections.Counter(); B = build(DEBUG, c); M = [D["meta"] for D in B]; n = sum(c.values()); q = lambda k: " ".join(f"{v:.3g}" for v in np.percentile([m[k] for m in M], [0, 10, 25, 50, 75, 90, 100]))
    print(f"{len(B)} laws from {n} trees"); [print(f"  {v / n:6.1%} {k}") for k, v in c.most_common()]; [print(k, dict(sorted(collections.Counter(m[k] for m in M).items()))) for k in ("p", "ops", "depth")]
    print("operators", dict(collections.Counter(o for m in M for o in m["kinds"]).most_common())); [print(f"{k:10} min 10 25 50 75 90 max:", q(k)) for k in ("snr_law", "snr", "growth", "tries")]
    print("all finite in both ranges:", all(np.isfinite(D[k]).all() for D in B for k in ("X", "y", "Xt", "ft", "Xe", "fe"))); [print(D["meta"]["seed"], D["truth"]) for D in B]; print("sha256 of the block", hashlib.sha256("".join(map(digest, B)).encode()).hexdigest()[:16])
if __name__ == "__main__" and sys.argv[1] == "save": test(); save(sys.argv[2])
