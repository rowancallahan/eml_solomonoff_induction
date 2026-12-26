"""Part 3: the full program (infer.fast, finite, polish, icept) against the enumerated posterior of blind.py.  Marks: check/part3_marks.md.
python check/full.py FIRST LAST -> one json line per set.  Own data, seeds 7410000 + i.  Reference = own space, prior by the page's rules with the code's prices, plus whatever the program found outside it."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time, math, itertools, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import blind as B, model as M, infer as G
from compare import tr, prog
from multiprocessing import Pool
B.BITS.update(prog | {k: M.PRIOR["bits"][k] for k in ("sub", "inv", "eml")}); B.W0 = M.W0; B.F.update(sub=np.subtract, inv=lambda a: 1 / a, eml=lambda a, b: np.exp(a) - np.log(b))     # the two words the page does not price
GROUPS = {"two": (2, (30, 100), 2, False), "five": (5, (100, 200), 1, False), "const": (1, (40, 100), 2, True), "exp": (2, (30, 100), 1, False)}   # inputs, rows, depth, constants
key = lambda v: tuple(np.round((lambda z: z * np.sign(z[np.argmax(np.abs(z) > 1e-3)]))((v - v.mean()) / v.std())[:16], 5))
def pool_of(X, depth, consts):
    p = X.shape[1]; x = [("x", j) for j in range(p)]; U = [f for f in B.F if f not in ("+", "*", "/", "sub", "eml")]
    def up(T, A): return [(u, a) for u in U for a in T] + [(b, a, c) for b in ("+", "*", "/", "sub", "eml") for a in A for c in A if (a != c or b in ("+", "eml")) and (b not in B.COM or a <= c)]
    T1 = x + up(x, x); T = T1 + (up(T1, T1) if depth == 2 else [(b, a, c) for b in "*/" for a in T1[p:] if len(a) == 2 for c in x if c != a[1] if b == "/" or True])
    out = {}
    for b, e in sorted(((B.bits([e], p), e) for e in dict.fromkeys(T)), key=lambda t: (t[0], str(t[1]))):
        v = B.val(e, X, None)
        if b < 30 and np.isfinite(v).all() and v.std() > 1e-9 * (1 + np.abs(v).max()) and G.finite(tr(e) if e[0] == "x" else tr(e), X.min(0), X.max(0), iter(())): out.setdefault(key(v), (e, b, v))
    C = [(u, (c, a)) for a in x for c, us in (("c*", ("exp", "sin", "cos")), ("c+", ("ln", "inv", "sqrt", "square", "cube", "sin"))) for u in us] if consts else []
    return out, C
def linear(V, b, y, Kmax, p):  # every sum of up to Kmax constant-free terms: log posterior against no term, by one vectorised elimination
    n = len(y); Z = np.array(V); Z = Z - Z.mean(1)[:, None]; Z /= np.linalg.norm(Z, axis=1)[:, None]; yc = y - y.mean(); tss = yc @ yc; c = Z @ yc / math.sqrt(tss); R = Z @ Z.T; l2 = math.log(2); out = [((), 0.)]
    ev = lambda r, K: (n - 1 - K) / 2 * math.log1p(n) - (n - 1) / 2 * np.log1p(n * np.clip(1 - r, 0, 1)); pr = lambda bits, K: math.lgamma(K + 1) - l2 * (bits + K)
    s = ev(c * c, 1) + pr(b, 1); out += [((int(i),), s[i]) for i in np.argsort(-s)[:4000]]; mass = np.exp(s).sum() * 1.
    i, j = np.triu_indices(len(b), 1); d = 1 - R[i, j] ** 2; ok = d > 1e-8; i, j, d = i[ok], j[ok], d[ok]; r = (c[i] ** 2 + c[j] ** 2 - 2 * R[i, j] * c[i] * c[j]) / d; s = ev(r, 2) + pr(b[i] + b[j], 2)
    q = np.argsort(-s)[:4000]; out += [((int(i[a]), int(j[a])), s[a]) for a in q]; tail = [s]
    if Kmax > 2:
        m = min(len(b), 110); T = np.array(list(itertools.combinations(np.argsort(b, kind="stable")[:m], 3))); A = R[T[:, :, None], T[:, None, :]]; ok = np.linalg.eigvalsh(A)[:, 0] > 1e-8; T, A = T[ok], A[ok]
        r = (c[T] * np.linalg.solve(A, c[T][:, :, None])[:, :, 0]).sum(1); s = ev(r, 3) + pr(b[T].sum(1), 3); out += [(tuple(sorted(map(int, T[a]))), s[a]) for a in np.argsort(-s)[:4000]]; tail.append(s)
    return out, sum(len(t) for t in tail) + len(b) + 1
def one(i):
    g = list(GROUPS)[i % 4]; p, ns, depth, consts = GROUPS[g]; r = np.random.default_rng(7410000 + i); n = ns[(i // 4) % 2]; X = r.uniform(.5, 3, (n, p)); T, C = pool_of(X, depth, consts); L = list(T.values())
    cheap = [l for l in L if l[1] < 15]; K = int(r.integers(0, 4)) if g != "exp" else int(r.integers(1, 3)); pick = [cheap[k] for k in r.choice(len(cheap), min(K, len(cheap)), replace=False)]; f = sum((r.choice((-1, 1)) * r.uniform(.5, 4) * (l[2] - l[2].mean()) / l[2].std() for l in pick), np.zeros(n)); truth = [str(l[0]) for l in pick]
    if g == "const" and i % 8 == 2: c = r.uniform(1, 4); f = 3 * np.sin(c * X[:, 0]); truth = ["sin(%.2f x)" % c]
    y = 5 + f + r.normal(size=n) if g != "exp" else np.exp(f * .3) + .1 * r.normal(size=n)
    t0 = time.time(); m, _ = G.fast(X, y, "normal", seed=0); F = m.finite(); b = max(F, key=lambda s: s.lp); st = m.polish(b); st = st if m.finite([st]) else b; end = m.icept(st); secs = time.time() - t0; null = m.score(0, ()).lp
    en, count = linear([l[2] for l in L], np.array([l[1] for l in L]), y, 3, p); ks = list(T); own = {}
    ops = [{q for q in M.nodes(tr(l[0])) if M.sub(tr(l[0]), q)[0] != "x"} for l in L]; subs = [{M.sub(tr(l[0]), q) for q in o} for l, o in zip(L, ops)]
    for S, lp in en:   # pointers: exact price wherever a part is shared
        if len(S) > 1 and any(subs[a] & subs[c] for a, c in itertools.combinations(S, 2)): lp += math.log(2) * sum(L[a][1] for a in S) - math.log(2) * B.bits(sorted((L[a][0] for a in S), key=lambda e: repr(tr(e))), p)
        own[0, tuple(sorted(ks[a] for a in S))] = lp, S
    lk = lambda S, top: B.lprior(S, top, p) - B.lprior((), 0, p)
    if (y > 0).mean() > .5:
        o = np.argsort([l[1] for l in L], kind="stable")[:24]
        for S in [(int(a),) for a in o] + [tuple(map(int, q)) for q in itertools.combinations(o, 2)]:
            E = tuple(L[a][0] for a in S); v = B.evidence(E, 1, X, y); own[1, tuple(sorted(ks[a] for a in S))] = v + lk(E, 1), S
    for S in [(e,) for e in C] + [(e, l[0]) for e in C for l in sorted(L, key=lambda l: l[1])[:12]]:
        v = B.evidence(S, 0, X, y); own[0, tuple(sorted(str(key(B.val(e, X, None))) if not B.nfree(e) else repr(tr(e)) for e in S))] = v + lk(S, 0), S
    def name(s):
        k = [repr(M.skel(e)) if M.nth(e) else key(M.ev(e, X, None)) for e in s.trees]; return s.top * bool(k), tuple(sorted(str(a) for a in k) if any(isinstance(a, str) for a in k) else sorted(k))
    found = {}; dup = 0.
    for s in F: k = name(s); dup += math.exp(s.lp - b.lp) * (k in found); found[k] = max(found.get(k, -math.inf), s.lp - null)
    form = {}
    for q in F: k = name(q); form[k] = max(form.get(k, (-math.inf, '')), (q.lp - null, ' + '.join(map(M.show, q.trees))))
    fin = {k: v[0] for k, v in own.items() if np.isfinite(v[0])}; common = [(k, found[k] - fin[k]) for k in found if k in fin]; ref = found | {k: max(v, found.get(k, -math.inf)) for k, v in fin.items()}
    w = np.array(list(ref.values())); lz = w.max() + math.log(np.exp(w - w.max()).sum()); fv = np.array(list(found.values())); lf = fv.max() + math.log(np.exp(fv - fv.max()).sum()); bk = max(found, key=found.get); rk = max(ref, key=ref.get)
    lead = [(k, d) for k, d in common if ref[k] > w.max() - 9]; plain = lambda k: k[0] == 0 and not any(isinstance(a, str) and "s" in a for a in k[1]); show = lambda k: ("exp: " if k[0] else "") + str([str(L[a][0]) if isinstance(a, int) else str(a) for a in own[k][1]]) if k in own else "outside"
    return dict(i=i, group=g, n=n, truth=truth, space=count, scored=len(found), behind=float(w.max() - found[bk]), same=bk == rk, best=" + ".join(map(M.show, b.trees)), exp=b.top, ref_best=show(rk), stated=float(math.exp(found[bk] - lf)), true=float(math.exp(ref[bk] - lz)), missing=float(1 - math.exp(np.logaddexp.reduce([ref[k] for k in found]) - lz)), dup=dup / float(np.exp(fv - fv.max()).sum()),
                worst=sorted(((round(d, 6), form[k][1], show(k)) for k, d in lead if plain(k) and abs(d) > 1e-6), key=lambda z: -abs(z[0]))[:4], dplain=float(max([abs(d) for k, d in lead if plain(k) and set(form[k][1].split(" + ")) == {M.show(tr(L[a][0])) for a in own[k][1] if isinstance(a, int)}], default=0)), dother_low=float(min([d for k, d in lead if not plain(k)], default=0)), dother_high=float(max([d for k, d in lead if not plain(k)], default=0)), polished=name(st) != name(b), dropped=bool(end.v[0] == 0 and len(end.trees) > 0 and not end.top), secs=round(secs, 1))
if __name__ == "__main__":
    a, b = map(int, sys.argv[1:3])
    with Pool(4) as P:
        for r in P.imap(one, range(a, b), 1): print(json.dumps(r), flush=True)
