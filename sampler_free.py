"""The true sampler without the list of terms: every equation the grammar can write, up to 40 bits and 3 terms.   python sampler_free.py test | run CASE k | bounds k | report FILES..
Case 1-3 of reference.py (2 inputs, 30 rows), no free constants, no pointers.  Here an equation is a WRITTEN form: ordered terms, ordered arguments; a function has the sum of the probabilities of all its forms.  So the prior is exactly the machine below, and drawing from it is running it:
    exp output?  yes 1 in 5.   Another term?  each time 1 in 2.   A term:  a plain input with probability V, else  tree():  one symbol by its price (2^-bits), then its arguments, each by tree() again.
Not a form of the space (constant or pointer drawn, over the limits, not finite on the box, terms dependent): refused, as a jump of the chain and as a proposal.
One step:   JUMP 1 in 10: a fresh draw, accept min(1, L'/L).   Else, equally often:   REPLACE one node of the n nodes by a fresh draw, accept L'/L * n/n';   ADD a fresh term at a random place, L'/L / 2;   DELETE one, L'/L * 2;   FLIP the output, L'/L * prior ratio.
The prices of what is redrawn cancel, because it is drawn from its own prior."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, functools, collections, numpy as np, model as M, infer, reference as R; from math import log; from scipy.special import logsumexp
LIMIT, KMAX, JUMP = 40., 3, .1; B = M.STD.bits; V = (M.STD.w - M.W0) / (1 - M.W0); OUT = M.STD.exp_output; ARGS = {o: 0 for o in ("x", "1")} | {o: 1 for o in M.U} | {o: 2 for o in M.B}
class Refused(Exception): pass  # a draw that is not an equation of the space
class Machine:
    def __init__(s, X, y, limit=LIMIT, kmax=KMAX, size=99, linear=False):
        s.X, s.y, s.p, s.limit, s.kmax, s.size, s.linear = X, y, X.shape[1], limit, kmax, size, linear; s.words = list(ARGS); s.cum = np.cumsum([2. ** -B[o] for o in s.words]); assert s.cum[-1] <= 1; s.lo, s.hi = X.min(0), X.max(0); s.P = np.r_[X, np.random.default_rng(0).uniform(s.lo, s.hi, (16, s.p))]; s.memo, s.cols, s.keys = {}, {}, {}
    def tree(s, rng, depth=0):
        i = int(np.searchsorted(s.cum, rng.random()))
        if i == len(s.words) or depth > 30: raise Refused  # the rest of the unit: constants and pointers
        o = s.words[i]; return ("x", int(rng.integers(s.p))) if o == "x" else (o, *(s.tree(rng, depth + 1) for _ in range(ARGS[o])))
    def term(s, rng): return ("x", int(rng.integers(s.p))) if rng.random() < V else s.tree(rng)
    def equation(s, rng):
        top, T = int(rng.random() < OUT), []
        while rng.random() < .5: T.append(s.term(rng))
        return top, tuple(T)
    def bits(s, e): return B[e[0]] + (log(s.p) / log(2) if e[0] == "x" else sum(map(s.bits, M.kids(e))))
    def prior(s, g):  # log probability that the machine writes g
        q = lambda t: (1 - V) * 2. ** -s.bits(t) + V / s.p * (t[0] == "x"); return log(OUT if g[0] else 1 - OUT) + (len(g[1]) + 1) * log(.5) + sum(log(q(t)) for t in g[1])
    def key(s, t):  # functions equal up to a + b t have one key; None: not allowed
        if t not in s.keys: s.keys[t] = infer.fkey(M.ev(t, s.P, None)) if M.finite(t, s.lo, s.hi, ()) else None
        return s.keys[t]
    def L(s, g):  # log evidence; -inf outside the space
        top, T = g
        if len(T) > s.kmax or top and (s.linear or not T) or sum(map(s.bits, T)) > s.limit or any(len(M.nodes(t)) > s.size for t in T): return -np.inf
        k = [s.key(t) for t in T]
        if None in k or len(set(k)) < len(k): return -np.inf
        k = (top, tuple(sorted(k)))
        if k not in s.memo: s.memo[k] = R.exact(top, tuple(sorted(T, key=repr)), s.X, s.y, 0, s.cols) if T else 0.
        return s.memo[k]
    def name(s, g): return g[0], tuple(sorted(s.key(t) for t in g[1]))
    def propose(s, g, rng, jump=JUMP):  # -> new equation, log of the correction beside L'/L
        top, T = g; T = list(T); K = len(T)
        if rng.random() < jump: return s.equation(rng), 0.
        kind = int(rng.integers(4))
        if kind == 0:
            if not K: raise Refused
            at = [(i, q) for i, t in enumerate(T) for q in M.nodes(t)]; i, q = at[rng.integers(len(at))]; T[i] = s.term(rng) if not q else M.sub(T[i], q, s.tree(rng)); return (top, tuple(T)), log(len(at) / sum(len(M.nodes(t)) for t in T))
        if kind == 1: T.insert(int(rng.integers(K + 1)), s.term(rng)); return (top, tuple(T)), -log(2)
        if kind == 2:
            if not K: raise Refused
            T.pop(int(rng.integers(K))); return (top, tuple(T)), log(2)
        return (1 - top, g[1]), log(OUT / (1 - OUT)) * (1 if not top else -1)
    def step(s, g, lg, rng, beta=1., jump=JUMP):  # target: prior * L^beta
        try: h, c = s.propose(g, rng, jump)
        except Refused: return g, lg
        l = s.L(h); return (h, l) if l > -np.inf and log(rng.random()) < beta * (l - lg) + c else (g, lg)
def anneal(m, g, betas, rng, back=False):  # annealed importance sampling: forward from the prior, or backward from an exact posterior draw -> log weight
    w, l = 0., m.L(g)
    for a, b in zip(betas[:-1], betas[1:]):
        if back: g, l = m.step(g, l, rng, a); w += (a - b) * l  # the forward run in reverse order
        else: w += (b - a) * l; g, l = m.step(g, l, rng, b)
    return w
def fresh(m, rng):  # a draw of the prior given that it is in the space
    while True:
        try: g = m.equation(rng)
        except Refused: continue
        if m.L(g) > -np.inf: return g
if __name__ == "__main__" and sys.argv[1] == "test":  # small space, all written forms listed: trees of at most 3 symbols, at most 1 term
    X, y = R.data(1); m = Machine(X, y, kmax=1, size=3); one = [("x", 0), ("x", 1), ("1",)]; T = {1: one, 2: [(u, a) for u in M.U for a in one]}; T[3] = [(u, a) for u in M.U for a in T[2]] + [(b, a, c) for b in M.B for a in one for c in one]; G = [(0, ())] + [(o, (t,)) for o in (0, 1) for n in T for t in T[n]]; l = np.array([m.prior(g) + m.L(g) for g in G]); ix = {g: i for i, g in enumerate(G)}; ok = np.isfinite(l); p = np.exp(np.where(ok, l, -np.inf) - logsumexp(l[ok])); rng = np.random.default_rng(1); c = np.zeros(len(G)); n = 400_000; g = (0, ()); lg = 0.
    for _ in range(n): g, lg = m.step(g, lg, rng); c[ix[g]] += 1
    d = np.abs(c / n - p).sum() / 2; print(f"{ok.sum()} written forms, distance of {n} steps to the exact posterior {d:.4f}"); assert d < .03
    q = np.zeros(len(G)); k = 0
    while k < 100_000:
        try: g = m.equation(rng)
        except Refused: continue
        if g in ix and ok[ix[g]]: q[ix[g]] += 1; k += 1
    e = np.exp([m.prior(g) for g in G]) * ok; print("the machine writes its prior: distance", round(np.abs(q / k - e / e.sum()).sum() / 2, 4)); assert np.abs(q / k - e / e.sum()).sum() / 2 < .03
elif __name__ == "__main__" and sys.argv[1] == "run":  # one chain; shares of the functions in the two halves
    case, k = int(sys.argv[2]), int(sys.argv[3]); X, y = R.data(case); m = Machine(X, y); rng = np.random.default_rng(1000 * case + k); n = int(os.environ.get("STEPS", 200_000)); g = fresh(m, rng); lg = m.L(g); C = [collections.Counter(), collections.Counter()]; show = {}
    for i in range(n):
        g, lg = m.step(g, lg, rng)
        if i >= n // 10:
            a = m.name(g); C[i >= n * .55].update([a]); b = sum(map(m.bits, g[1]))  # shown: the shortest form met
            if a not in show or b < show[a][0]: show[a] = b, ("exp: " * g[0] + " + ".join(map(M.show, g[1]))) or "no term"
    print(json.dumps(dict(case=case, chain=k, steps=n, functions=len(m.memo), halves=[{str(a): v for a, v in c.items()} for c in C], show={str(a): b[1] for a, b in show.items()})))
elif __name__ == "__main__" and sys.argv[1] == "bounds":  # both sides of log Z on data drawn from the model: linear output, inputs of case 1
    k = int(sys.argv[2]); X, _ = R.data(1); rng = np.random.default_rng(7_400_000 + k); m0 = Machine(X, X[:, 0] + X[:, 1] ** 2, linear=True); g = fresh(m0, rng); Z = np.array([M.ev(t, X, None) for t in g[1]]).T.reshape(len(X), -1); Z = Z - Z.mean(0); y = rng.standard_normal(len(X)) + (np.sqrt(len(X)) * np.linalg.svd(Z / np.linalg.norm(Z, axis=0), full_matrices=False)[0] @ rng.standard_normal(Z.shape[1]) if Z.shape[1] else 0)
    m = Machine(X, y, linear=True); r = dict(seed=k, truth=" + ".join(map(M.show, g[1])) or "no term")
    for n in (300, 3000): b = np.linspace(0, 1, n + 1) ** 3; r[str(n)] = [[anneal(m, fresh(m, rng), b, rng) for _ in range(8)], [anneal(m, g, b[::-1], rng, True) for _ in range(8)]]
    print(json.dumps(r))
elif __name__ == "__main__":
    Q = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; far = lambda a, b: sum(abs(a.get(k, 0) - b.get(k, 0)) for k in {*a, *b}) / 2
    for case in sorted({q["case"] for q in Q if "case" in q}):
        V = [q for q in Q if q.get("case") == case]; H = [{k: sum(q["halves"][h].get(k, 0) for q in V) for k in {k for q in V for k in q["halves"][h]}} for h in (0, 1)]; H = [{k: v / sum(h.values()) for k, v in h.items()} for h in H]; one = [{k: v / t for k, v in c.items()} for q in V for c in [collections.Counter(q["halves"][0]) + collections.Counter(q["halves"][1])] for t in [sum(c.values())]]; al = {k: sum(o.get(k, 0) for o in one) / len(one) for k in {k for o in one for k in o}}; name = {k: v for q in V for k, v in q["show"].items()}
        print(f"case {case}: {len(V)} chains of {V[0]['steps']} steps; first against second half, all chains {far(*H):.3f}; largest distance of one chain to all {max(far(o, al) for o in one):.3f}; best: " + "; ".join(f"{name[k]} {v:.3f}" for k, v in sorted(al.items(), key=lambda t: -t[1])[:5]))
    B = [q for q in Q if "truth" in q]
    if B:
        print("| log Z between (mean of 8 runs each side) | 300 steps | 3000 steps |\n|---|---|---|")
        for q in B: print(f"| {q['truth'][:60]} | " + " | ".join(f"{np.mean(q[n][0]):.2f} and {np.mean(q[n][1]):.2f}" for n in ("300", "3000")) + " |")
        for n in ("300", "3000"): d = np.array([np.mean(q[n][1]) - np.mean(q[n][0]) for q in B]); print(f"{n} steps: gap mean {d.mean():.2f}, largest {d.max():.2f}, smallest {d.min():.2f} nats")
