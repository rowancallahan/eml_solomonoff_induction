"""Each rule of notes/theory.md changed by itself on the scored equations kept by rules_run.py: how many of the open sets get another equation.   python rules_report.py OPEN OUT AUDIT
Better / worse, for the changed answers, against the known truth: first right terms (every detectable true term, nothing false), then found minus false terms; terms are compared by their form as in coverage.py, so another way to write a true term counts as false.
Equation = best score among the kept, finite ones, as in the package, before rounding of constants and the intercept test.  Kept: scores within 40 nats of the best, at most 400 per noise model.  The search itself is not run again under the changed rule."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, glob, pickle, itertools, collections, numpy as np, model as M; from math import lgamma, log, factorial; from scipy.special import logsumexp
P = M.STD; LN2 = log(2); os.environ["FROZEN"] = "9db2177"; sys.path.append(sys.argv[3]); import family, family_b, family_dense, post; GEN = {82: family, 83: family_b, 84: family_dense}
exec(open(os.path.dirname(os.path.abspath(__file__)) + "/coverage.py").read().split("def tree(t):")[1].split("if sys.argv")[0].join(["def tree(t):", ""]))
def judge(T, s):  # -> (right terms?, found - false)
    A = [(tree(t), t["seen"]) for t in GEN[s // 10000].draw(s)["meta"]["terms"]]; true = {post.form(a[0]): q for a, q in A if a}; F = [post.form(e) for e in T]; seen = {f for f, q in true.items() if q}; lost = sum(q and a is None for a, q in A); false = sum(f not in true for f in F); return seen <= set(F) and not false and not lost, len(seen & set(F)) - false
good = collections.defaultdict(collections.Counter)
def bits(T, p, done):  # done: pointers count finished parts only
    seen = []
    def b(e):
        if e[0] in ("x", "1"): return P.bits["x"] + np.log2(p) if e[0] == "x" else P.bits["1"]
        if e in seen: return P.bits["pointer"] + np.log2(len(seen))
        if not done and not M.nth(e): seen.append(e)
        c = P.bits[e[0]] + (0 if e[0] not in ("sc", "sh") else P.cf if len(e) == 2 else P.cr + M.rat_bits(e[2])) + sum(map(b, M.kids(e)))
        if done and not M.nth(e): seen.append(e)
        return c
    return sum(map(b, T))
def orders(T, p):  # exact sum over the orders of the roots, minus K! x the sorted order (only roots that share a part matter)
    f = lambda e: {M.sub(e, q) for q in M.nodes(e) if M.sub(e, q)[0] not in ("x", "1") and not M.nth(M.sub(e, q))}; n = collections.Counter(a for e in T for a in f(e)); S = [e for e in T if M.kids(e)]
    if max(n.values(), default=0) < 2 or len(S) > 6: return 0.
    return logsumexp([-LN2 * bits(q, p, False) for q in itertools.permutations(S)]) - log(factorial(len(S))) + LN2 * bits(S, p, False)
def width(m, q): D = m.design(q[1], q[4][1 + len(q[1]):]); return np.abs(D).max()
def no_icept(m, q):  # log Bayes factor of "no intercept" (Model.icept, constants from the fit found)
    top, T, lev, lpr, v = q[:5]; z = m.z @ m.z
    if top or not T: return -np.inf
    r = lambda v: (e := m.res(0, m.design(T, v[1 + len(T):]) @ v[:1 + len(T)])) @ e; l, u, _ = m.fit(0, T, np.array(v[1 + len(T):], float), a=0)
    return -np.inf if l == -np.inf else log(1 + m.N) / 2 - m.N / 2 * (np.log1p(m.N * r(np.r_[0., u]) / z) - np.log1p(m.N * r(v) / z))
Z = {int(q[:-2]): f for f in sorted(glob.glob(sys.argv[1] + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; ch, ex, big = collections.Counter(), collections.defaultdict(list), collections.Counter(); F = sorted(glob.glob(sys.argv[2] + "/*.pkl"))
for f in F:
    s = int(os.path.basename(f)[:-4]); R = pickle.load(open(f, "rb")); z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; w = max(R, key=lambda n: R[n]["logZ"]); r = R[w]; m = M.Model(X, y, w); A = r["kept"]; C = [q for q in A if q[5]]; big["sets without a finite equation kept, left out"] += not C
    if not C: continue
    lp = np.array([q[2] + q[3] for q in C]); i0 = int(np.argmax(lp)); p = X.shape[1]
    def rule(name, new, D=C):
        i = int(np.argmax(new)); d = D[i][:2] != C[i0][:2]; ch[name] += d
        if d: a, b = (judge(q[1], s) if not q[0] else (False, -len(q[1])) for q in (C[i0], D[i])); good[name]["better" if b > a else "worse" if b < a else "same"] += 1; good[name]["right won"] += b[0] and not a[0]; good[name]["right lost"] += a[0] and not b[0]
        if d: ex[name].append((s, round(float(new[i] - new[[q[:2] for q in D].index(C[i0][:2])]), 2) if C[i0][:2] in [q[:2] for q in D] else None))
    rep = lambda T: sum(lgamma(T.count(e) + 1) for e in set(T)); assert abs(m.lprior(*C[i0][:2]) - rep(C[i0][1]) - C[i0][3]) < 1e-9; near = np.flatnonzero(lp > lp[i0] - 12)
    rule("c! deleted", lp + [rep(q[1]) for q in C]); rule("pointer: finished parts", lp + [LN2 * (bits(q[1], p, False) - bits(q[1], p, True)) for q in C]); rule("sum over the orders", lp + [orders(q[1], p) for q in C])
    rule("limit 1e12 at the end too", np.where([width(m, q) >= 1e12 for q in C], -np.inf, lp)); N = C + [(*q, True) for q in r["nolimit"] if np.isfinite(q[2])]; N = N[:len(C)] + [q for q in N[len(C):] if all(M.finite(e, X.min(0), X.max(0), iter(th)) for e, th in M.State(*q[:5]).items())]; rule("no limit at the start", np.array([q[2] + q[3] for q in N]), N); big["graphs stopped by the start limit"] += r["dead"]; big["sets with such graphs"] += r["dead"] > 0
    al = np.array([q[2] + q[3] for q in A]); rule("no condition of finiteness on the box", al, A); b = lp.copy(); b[near] += [np.logaddexp(0, no_icept(m, C[i])) - LN2 for i in near]; b[np.setdiff1d(np.arange(len(C)), near)] = -np.inf; rule("intercept in the score, 1 : 1", b)
    for d in (1., 2., 4., 12.): Pd = M.Prior(nest=d); rule(f"nest = {d:.0f}", np.array([q[2] + q[3] - LN2 * (M.bits(q[1], p, .5, Pd) - M.bits(q[1], p, .5)) for q in C]))
    if w != "poisson":  # the prior on g: rss / tss is read back from the score
        N_, nd = m.N, np.array([len(q[1]) + sum(map(M.nth, q[1])) for q in C]); e = np.expm1(((N_ - 1 - nd) * np.log1p(N_) - 2 * (np.array([q[2] for q in C]) - m.c0)) / (N_ - 1)) / N_
        rule("prior on g (hyper-g/n)", np.array([m.c0 + (M.hyper(N_, N_ - 1, d, min(max(a, 1e-15), 1.))[2] if d else 0.) + q[3] for a, d, q in zip(e, nd, C)]))
    if len(R) == 2: d = R["normal"]["logZ"] - R["lognormal"]["logZ"]; big["two noise models"] += 1; big["their shares within 1 : 20"] += abs(d) < log(20); o = max(R, key=lambda n: max(q[2] + q[3] for q in R[n]["kept"] if q[5])); ch["noise by the best equation, not the sum"] += o != w
    big["exp output"] += C[i0][0]; big["free constant"] += any(map(M.nth, C[i0][1])); big["roots > 8"] += len(C[i0][1]) > 8; big["most roots"] = max(big["most roots"], len(C[i0][1])); big["most roots / N, %"] = max(big["most roots / N, %"], round(100 * len(C[i0][1]) / len(y)))
print(f"{len(F)} sets\n| rule changed | sets with another equation | better : worse : no difference | right terms won : lost | (set, lead in nats) |\n|---|---|---|---|---|"); [print(f"| {k} | {v} | {good[k]['better']} : {good[k]['worse']} : {good[k]['same']} | {good[k]['right won']} : {good[k]['right lost']} | {ex[k][:4]} |") for k, v in ch.items()]; print(dict(big))
