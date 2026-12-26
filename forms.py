"""How often was an equation scored in a longer form than necessary?  Count only, nothing is changed.   python forms.py OPEN RULES
Every root of the kept equations of rules_run.py without free constants and with 1 or 2 inputs is compared, up to a + b t, with ALL trees of up to 4 symbols (2 inputs) or 5 (1 input) by their values at 60 points of the inputs' box; roots with free constants: only a minus sign that a constant absorbs, and cos(x + c) for sin(x + c).
Also: "exp output without a term" is the constant again."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, glob, pickle, collections, numpy as np, model as M, infer; from functools import lru_cache
Z = {int(q[:-2]): f for f in sorted(glob.glob(sys.argv[1] + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; ins = lambda e: [e[1]] if e[0] == "x" else sorted({j for c in M.kids(e) for j in ins(c)}); ren = lambda e, d: ("x", d[e[1]]) if e[0] == "x" else (e[0], *[ren(c, d) if isinstance(c, tuple) else c for c in e[1:]]); L2 = np.log(2)
@lru_cache(None)
def table(k, pos):  # value class -> cheapest tree, on a fixed set of points: positive or both signs
    P = np.random.default_rng(1).uniform(.5 if pos else -2, 3 if pos else 2, (60, k)); T = {1: [("x", j) for j in range(k)] + [("1",)]}; D = {}
    for n in range(2, 6 if k == 1 else 5): T[n] = [(u, a) for u in M.U for a in T[n - 1]] + [(b, a, c) for i in range(1, n - 1) for b in M.B for a in T[i] for c in T[n - 1 - i] if b not in M.COMM or repr(a) <= repr(c)]
    for t in (t for n in T for t in T[n]):
        q = infer.fkey(M.ev(t, P, None))
        if q is not None and (q not in D or M.bits([t], 2, .5) < M.bits([D[q]], 2, .5) - 1e-9): D[q] = t
    return P, D
@lru_cache(None)
def short(e, pos):  # -> a cheaper equal tree or None
    J = ins(e)
    if M.nth(e): f = infer_same(e); return f if f != e else None
    if not 1 <= len(J) <= 2 or e[0] == "x": return None
    P, D = table(len(J), pos); d = {j: i for i, j in enumerate(J)}; t = D.get(infer.fkey(M.ev(ren(e, d), P, None))); back = {i: j for j, i in d.items()}; t = t and M.canon(ren(t, back)); return t if t and M.bits([t], 9, .5) < M.bits([e], 9, .5) - 1e-9 else None
import reference; infer_same = reference.same
c = collections.Counter(); ex = collections.Counter(); chg = []
for f in sorted(glob.glob(sys.argv[2] + "/*.pkl")):
    s = int(os.path.basename(f)[:-4]); R = pickle.load(open(f, "rb")); w = max(R, key=lambda n: R[n]["logZ"]); C = [q for q in R[w]["kept"] if q[5]]; X = np.load(Z[s])[f"{s}_X"]; p = X.shape[1]; lo = X.min(0); new = {}; sh = np.exp([q[2] + q[3] - max(a[2] + a[3] for a in C) for q in C]); sh /= max(sh.sum(), 1e-300); hit = []; c["sets"] += 1
    for q, a in zip(C, sh):
        g = [short(e, bool(all(lo[j] > 0 for j in ins(e)))) for e in q[1]]; T = tuple(sorted((b or e for b, e in zip(g, q[1])), key=repr)); top = q[0] * bool(q[1]); long = any(g); c["equations"] += 1; c["in a longer form"] += long; c["exp output without a term"] += q[0] and not q[1]; hit.append(long); [ex.update([f"{M.show(e)} -> {M.show(b)}"]) for b, e in zip(g, q[1]) if b and p < 0 or b]
        gain = L2 * (M.bits(q[1], p, .5) - M.bits(T, p, .5)) if long and len(set(T)) == len(T) or long and any(map(M.nth, T)) else 0.; k = (top, T); v = q[2] + q[3] + gain; new[k] = max(new.get(k, -np.inf), v)
    if not C: c["sets without a finite equation kept"] += 1; continue
    c["sets with one"] += any(hit); i = int(np.argmax(sh)); c["the answer itself"] += hit[i]; c["probability in longer forms, sum over sets"] += float(sh[np.array(hit)].sum()); q = C[i]; g = [short(e, bool(all(lo[j] > 0 for j in ins(e)))) for e in q[1]]; mine = (q[0] * bool(q[1]), tuple(sorted((b or e for b, e in zip(g, q[1])), key=repr))); best = max(new, key=new.get)
    if best != mine: chg.append((s, new[best] - new[mine], " + ".join(map(M.show, mine[1]))[:90], "->", " + ".join(map(M.show, best[1]))[:90]))
print(dict(c)); print("most frequent:", ex.most_common(12)); print("answers that would change:", len(chg)); [print("  ", *a) for a in chg]
