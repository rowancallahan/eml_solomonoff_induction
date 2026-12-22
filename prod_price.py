"""Whole-product EML-node prices: an equation costs the EML nodes its circuit needs, 1 bit each. notes/prod_price.md. usage: python prod_price.py check | block1 | dev DIR
A product of powers is ONE symbol: exp(u + sum_i r_i ln g_i) = K + 1 nodes (one exp, K ln; u: an optional exponential factor). form(tree) is the normal form, bits(trees, p) its code length.
Code of a graph (all symbols of one position share 1 / 2^LZ): x_j, 1, pointer, add, sub, neg, sc, sh: weight 1 (0 nodes); ln, sin, cos, eml: 1/2 (1 node); P (product without u), E (with u; exp(u) is E with K = 0): weight 1, then
  K factors ~ Geometric(1/2) = K + 1 bits = the nodes, as a set (log2 K! back, like the roots of model.py); each exponent r by the model's rational code, rat_bits(r) + log2(1.061); each g_i and u is again a tree. Nothing else is chosen."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, types, itertools, collections, numpy as np; from fractions import Fraction as F; from math import isqrt, lgamma
import graph_eml as G
LN2, H, ONE = G.LN2, F(1, 2), ("1",); NODE = dict(ln=1, sin=1, cos=1, eml=1, add=0, sub=0, neg=0, sc=0, sh=0, P=0, E=0, x=0, ptr=0) | {"1": 0}
LZ = np.log2(sum(2. ** -n for n in NODE.values())); assert LZ == np.log2(12); RC = np.log2(1.061)  # sum over r != 0 of 2^-rat_bits(r) <= 1.061
nth = lambda f: (f[0] in ("sc", "sh") and len(f) == 2) + (0 if f[0] in ("x", "1") else sum(nth(g) for g, _ in f[2]) + (nth(f[1]) if f[1] else 0) if f[0] == "P" else sum(nth(c) for c in f[1:] if isinstance(c, tuple)))
# a monomial: (c, u, L) = c * exp(u) * prod g^r; c: Fraction or None (one free constant); u: {term: weight}, None = no exponential factor; L: [(g, r)]
sq2 = lambda g: ("P", None, ((g, F(2)),))  # |g|^q is written (g^2)^(q/2)
even = lambda r: r.denominator == 1 and r % 2 == 0
def merge(L):  # equal factors without free constants are one factor
    d, out = collections.Counter(), []
    for g, r in L:
        if nth(g): out.append((g, r))
        else: d[g] += r
    return sorted(out + [(g, r) for g, r in d.items() if r], key=repr)
def factors(L):  # merge, and an integer power of g^2 is a power of g
    L = merge(L); return merge([(g[2][0][0], 2 * r) if g[0] == "P" and g == sq2(g[2][0][0] if g[2] else 0) and r.denominator == 1 else (g, r) for g, r in L])
def mul(a, b): return None if None in (a[0], b[0]) else a[0] * b[0], a[1] + b[1], factors(a[2] + b[2])
def power(m, r):
    c, U, L = m
    if r.denominator == 2:  # sqrt(g^2) = |g|, not g; the root of a rational must be rational, or it stays a factor of its own
        if c is not None and (c < 0 or isqrt(c.numerator) ** 2 != c.numerator or isqrt(c.denominator) ** 2 != c.denominator): return F(1), [], [(build(m), r)]
        c = c and F(isqrt(c.numerator), isqrt(c.denominator)) ** r.numerator
    else: c = c and c ** r.numerator
    return c, [(t, w * r) for t, w in U], factors([(sq2(g), q * r / 2) if r.denominator == 2 and even(q) else (g, q * r) for g, q in L])
def scaled(c, t): return t if c == 1 else ("neg", t) if c == -1 else ("sc", t) if c is None else ("sc", t, c)
def addup(T, sh=()):  # sum of weighted terms (t, w) + shift, written one way
    d = [(t, w) for t, w in T if nth(t)] + [(t, w) for t, w in merge([(t, w) for t, w in T if not nth(t)])]; d = sorted([((t, F(1)) if t[0] == "sc" and len(t) == 2 else (t, w)) for t, w in d], key=lambda q: (q[1] < 0, repr(q)))
    if not d: return ("sh", ONE, *sh) if sh is not None and len(sh) else None
    e = scaled(*d[0][::-1])
    for t, w in d[1:]: e = ("sub", e, scaled(-w, t)) if w < 0 else ("add", *sorted((e, scaled(w, t)), key=repr))
    return e if sh == () else ("sh", e, *(() if sh is None else sh))
def terms(f):  # a form as a sum: [(term, weight)], shift (0, None = free, or a rational)
    o = f[0]; plus = lambda a, b: None if None in (a, b) else a + b
    if o in ("add", "sub"): (A, a), (B, b) = terms(f[1]), terms(f[2]); s = 1 if o == "add" else -1; return A + [(t, s * w) for t, w in B], plus(a, None if b is None else s * b)
    if o == "neg" or o == "sc" and len(f) == 3: w = F(-1) if o == "neg" else F(f[2]); A, a = terms(f[1]); return [(t, w * q) for t, q in A], a and a * w
    if o == "sh": A, a = terms(f[1]); return A, None if len(f) == 2 else plus(a, F(f[2]))
    return [(f, F(1))], F(0)
def mono(f):  # a form as a monomial
    o = f[0]
    if o == "1": return F(1), [], []
    if o == "P": return F(1), [(f[1], F(1))] if f[1] else [], list(f[2])
    if o in ("neg", "sc"): c, U, L = mono(f[1]); return None if o == "sc" and len(f) == 2 else c and c * (F(-1) if o == "neg" else F(f[2])), U, L
    return F(1), [], [(f, F(1))]
def build(m):
    c, U, L = m; L = factors(L); u = U[0][0] if len(U) == 1 and U[0][1] == 1 else None if not U else addup([(t, w * r) for v, r in U for t, w in terms(v)[0]], (lambda s: () if s == 0 else None if s is None else (s,))(sum((terms(v)[1] or 0) * r for v, r in U) if all(terms(v)[1] is not None for v, _ in U) else None))
    return scaled(c, ONE if not L and u is None else L[0][0] if u is None and len(L) == 1 and L[0][1] == 1 else ("P", u, tuple(L)))
POW = dict(sq=F(2), cube=F(3), sqrt=H, inv=F(-1))
def form(e):  # a sum with logs in it is written one way as well (ln x - ln y = -(ln y - ln x))
    f = form1(e); T, s = terms(f); return addup(T) or ("sc", ONE, F(0)) if f[0] in ("neg", "add", "sub") and s == 0 and any(t[0] == "ln" for t, _ in T) else f
def form1(e):
    o = e[0]
    if o in ("x", "1"): return e
    A = [form(c) for c in e[1:] if isinstance(c, tuple)]
    if o in ("neg", "sc"): return build(mono((o, A[0], *e[2:])))
    if o in ("mul", "div"): return build(mul(mono(A[0]), mono(A[1]) if o == "mul" else power(mono(A[1]), F(-1))))
    if o in POW: return build(power(mono(A[0]), POW[o]))
    if o == "exp":  # ln terms with rational weights leave the exponent as factors
        T, s = terms(A[0]); K = [t[0] == "ln" for t, _ in T]
        if not any(K): return ("P", A[0], ())
        m = (None if s is None else F(1), [], [])
        for (t, w), k in zip(T, K):
            if k: m = mul(m, power(mono(t[1]), w)) if w.denominator <= 2 else mul(m, (F(1), [], [(t[1], w)]))
        r = addup([q for q, k in zip(T, K) if not k], () if not s else (s,)); return build(mul(m, (F(1), [(r, F(1))] if r else [], [])))
    if o == "ln":  # ln of a product = the sum of the logs
        c, U, L = mono(A[0])
        if c == 0 or c not in (None, 1) or not L and not U: return ("ln", A[0])
        return addup([(("ln", sq2(g)), r / 2) if even(r) else (("ln", g), r) for g, r in L] + [(t, w * r) for u, r in U for t, w in terms(u)[0]], None if c is None or any(terms(u)[1] is None for u, _ in U) else (lambda s: (s,) if s else ())(sum(terms(u)[1] * r for u, r in U)))
    return (o, *(sorted(A, key=repr) if o == "add" else A), *e[1 + len(A):])
def bits(trees, p, forms=False):
    seen = set()
    def b(f):
        o = f[0]
        if o in ("x", "1"): return LZ + (np.log2(p) if o == "x" else 0.)
        if f in seen: return LZ + np.log2(len(seen))
        if not nth(f): seen.add(f)
        if o == "P": u, L = f[1:]; return LZ + len(L) + 1 - (lgamma(len(L) + 1) - sum(lgamma(k + 1) for k in collections.Counter(L).values())) / LN2 + (b(u) if u else 0) + sum(G.rat_bits(r) + RC + b(g) for g, r in L)
        return LZ + NODE[o] + (0 if o not in ("sc", "sh") else G.CF if len(f) == 2 else G.CR + G.rat_bits(f[2])) + sum(b(c) for c in f[1:] if isinstance(c, tuple))
    return sum(b(f) for f in (trees if forms else map(form, trees)))
def lprior(top, trees, p, bits=bits):  # log2; everything around bits() is model.py's
    K = len(trees); return (lgamma(K + 1) - sum(lgamma(trees.count(e) + 1) for e in set(trees))) / LN2 - (K + 1 + 2 * top + np.log2(1.25) + bits(trees, p))
def trees(n, un, bi, leaves):
    T = {1: leaves}
    for k in range(2, n + 1): T[k] = list(dict.fromkeys([(u, a) for u in un for a in T[k - 1]] + [G.canon((o, a, b)) for o in bi for i in range(1, k - 1) for a in T[i] for b in T[k - 1 - i]]))
    return [t for k in T for t in T[k]]
def check(n=5):
    """(1) Every constant-free tree of <= n symbols built of products, powers, exp, ln, neg over x1, x2: form() keeps the values, is its own normal form, and equal functions have equal prices. (2) Kraft: the mass of all distinct graphs of small size is <= 1."""
    rng = np.random.default_rng(0); X = np.r_[rng.uniform(.6, 1.7, (6, 2)), rng.uniform(-1.7, -.6, (3, 2)), rng.uniform(.6, 1.7, (3, 2)) * [1, -1], rng.uniform(.6, 1.7, (3, 2)) * [-1, 1]]
    def val(f):  # values of a form
        o = f[0]
        if o != "P": return G.ev(f, X, None) if o in ("x", "1") else float(f[2]) * val(f[1]) if o == "sc" else float(f[2]) + val(f[1]) if o == "sh" else (G.U[o](val(f[1])) if o in G.U else G.B[o](val(f[1]), val(f[2])))
        v = np.exp(val(f[1])) if f[1] else np.ones(len(X))
        for g, r in f[2]: v = v * (val(g) ** r.numerator if r.denominator == 1 else np.sqrt(val(g)) ** r.numerator if r.denominator == 2 else np.exp(float(r) * np.log(val(g))))
        return v
    T = trees(int(n), [*POW, "neg", "exp", "ln"], ["mul", "div"], [("x", 0), ("x", 1)]); groups, bad, dom = collections.defaultdict(dict), 0, 0
    for t in T:
        f = form(t); a, b = G.ev(t, X, None), val(f); ok = np.isfinite(a) & np.isfinite(b)
        if not np.isfinite(a[:6]).all() or np.abs(a[:6]).max() > 1e6 or np.abs(a[:6]).min() < 1e-6: continue
        assert np.allclose(a[:6], b[:6], rtol=1e-6), (t, f); dom += not np.allclose(a[ok], b[ok], rtol=1e-6); assert form2(f) == f, (t, f, form2(f))
        groups[tuple(float(f"{v:.7e}") if np.isfinite(v) else None for v in a)].setdefault(round(bits([t], 2), 6), t)
    multi = [g for g in groups.values() if len(g) > 1]; print(f"{len(T)} trees, {sum(1 for _ in groups)} functions; {len(multi)} functions with more than one price; {dom} trees whose form has another sign where some input is negative")
    for g in multi[:12]: print("  ", {k: G.show(t) for k, t in g.items()})
    A = sorted({form(t) for t in trees(4, [*G.U, "sc", "sh"], [*G.B], [("x", 0), ONE])}, key=repr); w = np.array([2. ** -(bits([f], 1, True)) for f in A]); print(f"mass of the {len(A)} distinct trees of <= 4 symbols: {w.sum():.4f}"); assert w.sum() <= 1
    A = sorted({form(t) for t in trees(3, [*G.U, "sc", "sh"], [*G.B], [("x", 0), ONE])}, key=repr); S = [(), *[(a,) for a in A], *itertools.combinations_with_replacement(A, 2)]; b = lambda T, p: bits(T, p, True)
    m = sum(2. ** lprior(t, x, 1, b) for x in S for t in (0, 1)); print(f"mass of the {2 * len(S)} graphs with <= 2 such roots of <= 3 symbols: {m:.4f}"); assert m <= 1
    n = lambda k: sum(1 for _ in range(k)); L = [q for a in range(1, 400) for b in range(1, 400) if np.gcd(a, b) == 1 for q in (F(a, b), F(-a, b))]; e = sum(2. ** -(G.rat_bits(r) + RC) for r in L); print(f"exponents: {e:.4f}"); assert e <= 1
def form2(f):  # form of a form
    return f if f[0] in ("x", "1") else build(mono((f[0], form2(f[1]), *f[2:]))) if f[0] in ("neg", "sc") else build((F(1), [(form2(f[1]), F(1))] if f[1] else [], [(form2(g), r) for g, r in f[2]])) if f[0] == "P" else form(f) if not any_P(f) else f
any_P = lambda f: f[0] == "P" or any(any_P(c) for c in f[1:] if isinstance(c, tuple))
def node_bits(trees, p):  # the per-op rule of notes/node_prices.md
    import prior_mix as PM; w = dict(zip(PM.SY, PM.norm(PM.nodes_w(1)))); w0 = dict(zip(PM.SY, PM.norm(PM.W0))); f = PM.feat(0, trees, p); return G.bits(trees, p) + sum(k * (w[s] - w0[s]) for s, k in zip(PM.SY, f))
PR = {"today": G.bits, "per-op": node_bits, "whole product": bits}
def one(seed):
    """Block 1, one draw: evidence (no prior in it) of the truth's encodings and of both stored answers, then the log posterior under each price list. States are scored by the model.py the runs used; no search."""
    import bench_rand as BR, rand_diag as D, subprocess; MO = types.ModuleType("MO"); exec(subprocess.check_output(["git", "show", "f258d6a:model.py"], text=True), MO.__dict__); R = [r for r in map(json.loads, open("results/node_prices_block1.jsonl")) if r["seed"] == seed]; fam = R[0]["fam"]; d = BR.draw(seed, fam); X, y = d["X"], d["y"]; n0 = BR.FIT[d["meta"]["noise_family"]]; p = X.shape[1]
    N = [n0] + [m for m in ("normal", "lognormal") if m != n0 and n0 != "poisson" and y.min() > 0]; M = {n: MO.Model(X, y, n) for n in N}; srt = lambda T: tuple(sorted(map(G.canon, T), key=repr)); M2 = G.Model(d["Xt"], d["ft"])
    T = [(t, srt(E)) for t, E in D.truths(d["terms"], fam)]; T = [q for q in T if D.exact(M2, *q)[0] < 1e-6]; assert T, seed; W, cut = [], 0
    for r in R:
        if r.get("key") is None or len(r["key"]) >= 300: cut += 1; continue
        t, E = D.parse(r["key"]); q = (t, srt(E)); L = [(s.lev, n) for n, m in M.items() for s in [m.score(*q)]]; j = int(np.argmin([abs(l - r["lev"]) for l, _ in L])); (T if r["recovered"] else W).append(q); r["off"] = L[j][0] - r["lev"]
    lp = {k: {w: max([m.score(*q).lev + LN2 * lprior(*q, p, f) for q in set(Q) for m in M.values()], default=None) for w, Q in (("truth", T), ("wrong", W))} for k, f in PR.items()}
    return dict(seed=seed, fam=fam, nb=d["meta"]["noise_family"].startswith("nb"), truth=d["truth"], cut=cut, off=[r.get("off") for r in R], rec=[r["recovered"] for r in R], arm=[r["arm"] for r in R], lp={k: {w: v if v is None else float(v) for w, v in x.items()} for k, x in lp.items()})
def block1(out="results/prod_price_block1.jsonl"):
    from multiprocessing import Pool; seeds = sorted({json.loads(l)["seed"] for l in open("results/node_prices_block1.jsonl")})
    with Pool(4) as P: R = [r for r in P.imap_unordered(one, seeds, 1)]
    open(out, "w").writelines(json.dumps(r) + "\n" for r in sorted(R, key=lambda r: r["seed"])); table(out)
def table(out="results/prod_price_block1.jsonl"):
    R = [json.loads(l) for l in open(out)]; g = {(r["seed"], k): r["lp"][k]["truth"] - r["lp"][k]["wrong"] for r in R for k in PR if r["lp"][k]["wrong"] is not None}
    print("draws with a stored wrong answer: is the truth ahead of the best of them?\n| draws | n | " + " | ".join(PR) + " |\n" + "|---" * (2 + len(PR)) + "|")
    for nm, S in [("all", R), ("without negative binomial", [r for r in R if not r["nb"]]), ("negative binomial", [r for r in R if r["nb"]])] + [(f + ", not nb", [r for r in R if r["fam"] == f and not r["nb"]]) for f in sorted({r["fam"] for r in R})]:
        S = [r["seed"] for r in S if (r["seed"], "today") in g]; print(f"| {nm} | {len(S)} | " + " | ".join(str(sum(g[s, k] > 0 for s in S)) for k in PR) + " |")
    for r in R:
        v = [g.get((r["seed"], k)) for k in PR]
        if v[0] is not None and len({x > 0 for x in v}) > 1: print(r["seed"], r["fam"], "nb" * r["nb"], r["truth"][:70], "truth ahead by (nats)", [round(x, 1) for x in v], dict(zip(r["arm"], r["rec"])))
def dev(d):
    """The 120 saved v2 runs of prior_mix.md: MAP over the scored states (cache) and with the truth's states added, recovered draws. States with one normal form count once in logZ."""
    import prior_mix as PM; z = PM.Saved(d); out = {}
    for full in (0, 1):
        for k, f in PR.items():
            o = []
            for i, r in enumerate(z.R):
                b = {}
                for n, q in r["runs"].items():
                    L = q["lev"] + LN2 * np.array([lprior(t, T, r["meta"]["p"], f) for t, T in q["k"]]) if (k, n) not in q.setdefault("L", {}) else q["L"][k, n]; q["L"][k, n] = L; L = np.where(q["new"] & (not full), -np.inf, L)
                    F_ = q.setdefault("F_", [(t, tuple(sorted(map(form, T), key=repr))) for t, T in q["k"]]); best = {}
                    for key, l in zip(F_ if k == "whole product" else q["k"], L): best[key] = max(best.get(key, -np.inf), l)
                    b[n] = PM.logsumexp(list(best.values())), int(np.argmax(L))
                n = max(b, key=lambda n: b[n][0]); o.append(z.ok(i, n, b[n][1]))
            out[full, k] = np.array(o)
    print(f"| states | prices | recovered of {len(z.R)} | gained | lost | " + " | ".join(PM.BR.FUNC) + " |\n" + "|---" * 11 + "|")
    for (full, k), o in out.items(): a = out[full, "today"]; print(f"| {'+ truth' if full else 'cache'} | {k} | {o.sum()} | {(o & ~a).sum()} | {(a & ~o).sum()} | " + " | ".join(str(o[z.fam == f].sum()) for f in PM.BR.FUNC) + " |")
    for full in (0, 1): a, c = out[full, "today"], out[full, "whole product"]; print("changed", ["cache", "+ truth"][full], [(r["meta"]["seed"], r["truth"][:60], "gained" if y else "lost") for r, x, y in zip(z.R, a, c) if x != y])
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
