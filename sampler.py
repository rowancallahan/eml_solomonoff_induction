"""A true sampler: Metropolis-Hastings that converges to the exact posterior, on the small spaces of reference.py where that posterior is known in full.
    python sampler.py exact CASE DIR k/n     evidence of every equation of the space (slow, once; n parts side by side)
    python sampler.py run CASE DIR           distance to the exact posterior against the number of steps

The target is  pi(G) = p(G) L(G) / Z:  p = prior 2^-length, L = evidence (reference.py), Z = their sum.
One step from equation G, with terms t_1 .. t_K out of the list T:
    1 time in 10    JUMP    draw G' from the prior                                       accept with min(1, L(G') / L(G))
    otherwise       ADD     a term drawn from T            (1 in 3)
                    DELETE  one of the terms               (1 in 3)
                    SWAP    one of the terms for one of T  (1 in 6)
                    FLIP    linear output <-> exp output   (1 in 6)                       accept with min(1, pi(G') / pi(G) * back / forth)
A proposal outside the space is refused; the chain stays where it is and that counts as a step.
Why it is right: every kind of step alone leaves pi unchanged, and a jump can reach every equation from everywhere.
How fast, for certain: a jump lands on G' with probability at least p(G') L(G') / Lmax = (Z / Lmax) pi(G'), so after n steps the distance is at most (1 - Z / (10 Lmax))^n."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, glob, json, numpy as np, model as M, reference as R
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
JUMP = .1

class Space:
    def __init__(s, case):
        s.X, s.y = R.data(case); s.G, s.T, _ = R.space(s.X, s.y, *R.CASES[case][4:]); s.T = sorted(s.T, key=repr); m = M.Model(s.X, s.y)
        s.at = {t: i for i, t in enumerate(s.T)}; s.S = [(top, tuple(sorted(s.at[t] for t in terms))) for top, terms in s.G]; s.ix = {g: i for i, g in enumerate(s.S)}; assert len(s.ix) == len(s.G)
        s.prior = np.array([m.lprior(*g) for g in s.G]); s.prior -= logsumexp(s.prior)

def moves(s, i):
    """Every local proposal from equation i: [(j, probability forth, probability back)]; what leads outside the space is not listed."""
    top, t = s.S[i]; K, n = len(t), len(s.T); out = []; same = lambda a, x: a.count(x)
    def put(g, forth, back):
        j = s.ix.get(g)
        if j is not None and j != i: out.append((j, forth, back))
    for x in range(n):
        a = tuple(sorted(t + (x,))); put((top, a), 1 / 3 / n, 1 / 3 * same(a, x) / (K + 1))                                     # ADD x, back: DELETE one of its copies
        for o in set(t): b = list(t); b.remove(o); b = tuple(sorted(b + [x])); put((top, b), 1 / 6 * same(t, o) / K / n, 1 / 6 * same(b, x) / K / n)   # SWAP o for x
    for o in set(t): b = list(t); b.remove(o); put((top, tuple(b)), 1 / 3 * same(t, o) / K, 1 / 3 / n)                           # DELETE o, back: ADD it
    put((1 - top, t), 1 / 6, 1 / 6)                                                                                              # FLIP
    return out

def matrix(s, lpi):
    """The local steps as a matrix P: P[i, j] = probability to go from i to j (the diagonal takes what is refused)."""
    I, J, V = [], [], []
    for i in range(len(s.G)):
        for j, forth, back in moves(s, i):
            if np.isfinite(lpi[j]): I.append(i); J.append(j); V.append(forth * min(1., np.exp(min(lpi[j] - lpi[i], 700.)) * back / forth) if np.isfinite(lpi[i]) else forth)
    P = csr_matrix((V, (I, J)), shape=(len(s.G),) * 2); stay = 1 - np.asarray(P.sum(1)).ravel(); assert stay.min() > -1e-12; return P, stay

def law(s, P, stay, L, start, steps):
    """The exact distribution of the chain after n steps, no simulation: yields (n, distribution)."""
    p = np.exp(s.prior); o = np.argsort(-L); Ls, ps = L[o], p[o]; ratio = np.exp(np.maximum(Ls - Ls[0], -700))
    q = np.zeros(len(p)); q[start] = 1.; PT = P.T.tocsr()
    def jump(q):  # new[j] = p[j] * sum_i q[i] min(1, L[j] / L[i]) + refused; sorted by L, two running sums are enough
        qs = q[o]; w = np.where(qs > 0, qs / ratio, 0); better = np.cumsum(w); worse = 1 - np.cumsum(qs); land = ps * (ratio * better + np.maximum(worse, 0))   # i at least as good as j: L[j] / L[i]; i worse: 1
        cp, cl = np.cumsum(ps), np.cumsum((ps * ratio)[::-1])[::-1] - ps * ratio; refuse = 1 - (cp + cl / ratio); out = np.empty_like(q); out[o] = land + qs * refuse; return out
    for n in range(steps + 1):
        yield n, q
        q = JUMP * jump(q) + (1 - JUMP) * (PT @ q + stay * q)

def chain(s, L, lpi, start, steps, rng):
    """The sampler itself, as in the text above: returns the equation after every step."""
    cum = np.cumsum(np.exp(s.prior)); i = start; path = np.empty(steps, int); memo = {}
    for n in range(steps):
        if rng.random() < JUMP:
            j = min(int(np.searchsorted(cum, rng.random() * cum[-1])), len(L) - 1); accept = np.exp(min(L[j] - L[i], 0.))
        else:
            if i not in memo: m = moves(s, i); memo[i] = [a[0] for a in m], np.cumsum([a[1] for a in m]), [a[2] / a[1] for a in m]
            to, c, back = memo[i]; k = int(np.searchsorted(c, rng.random())); j = i; accept = 0.   # beyond the listed ones: outside the space, refused
            if k < len(to): j = to[k]; accept = np.exp(min(lpi[j] - lpi[i], 700.)) * back[k]
        if rng.random() < accept: i = j
        path[n] = i
    return path

far = lambda a, b: float(np.abs(a - b).sum() / 2)   # total variation: the largest error in the probability of any statement

if __name__ == "__main__":
    case, DIR = int(sys.argv[2]), sys.argv[3]; s = Space(case)
    if sys.argv[1] == "exact":
        k, n = map(int, sys.argv[4].split("/")); C = {}; np.savez(f"{DIR}/evidence_{case}_{k}_{n}.npz", L=np.array([R.exact(*g, s.X, s.y, 1, C) for g in s.G[k::n]])); sys.exit()
    F = glob.glob(f"{DIR}/evidence_{case}_*_*.npz"); n = len(F); L = np.empty(len(s.G)); assert n and all(f.endswith(f"_{n}.npz") for f in F)
    for f in F: k = int(f.split("_")[-2]); L[k::n] = np.load(f)["L"]
    lpi = s.prior + L; Z = logsumexp(lpi); pi = np.exp(lpi - Z); gap = JUMP * np.exp(Z - L.max()); worst = JUMP * np.exp(Z - (len(s.y) - 1) / 2 * np.log1p(len(s.y))); start = s.ix[0, ()]
    P, stay = matrix(s, lpi); flow = P.multiply(pi[:, None]).tocsr(); assert abs(flow - flow.T).max() < 1e-12  # detailed balance of the local steps, checked for every pair
    one = next(q for n, q in ((n, q) for n, q in law(s, P, stay, L, start, 1)) if n == 1); assert abs(one.sum() - 1) < 1e-9; print(f"case {case}: {len(s.G)} equations; best: {'exp: ' * s.G[np.argmax(pi)][0]}{' + '.join(map(M.show, s.G[np.argmax(pi)][1])) or 'no term'}, {pi.max():.3f}")
    N = 100_000; paths = [chain(s, L, lpi, start, N, np.random.default_rng(100 * case + c)) for c in range(8)]; show = sorted({int(round(10 ** (e / 4))) for e in range(0, 21)}); laws = {}; top = max(m for m in show if m <= 10_000)
    for m, q in law(s, P, stay, L, start, top):
        if m in show: laws[m] = far(q, pi)
        if m == top: left = q
    print("| steps | distance of the chain's distribution, exact | guaranteed: at most | 8 chains: distance of the visited shares | one chain (median) |\n|---|---|---|---|---|"); rows = []
    for m in show:
        cnt = [np.bincount(p[:m], minlength=len(pi)) / m for p in paths]; rows.append((m, laws.get(m), min(1., np.exp(m * np.log1p(-gap))), far(np.mean(cnt, 0), pi), float(np.median([far(c, pi) for c in cnt])))); print("| {} | {} | {:.3g} | {:.3f} | {:.3f} |".format(m, "-" if rows[-1][1] is None else f"{rows[-1][1]:.2e}", *rows[-1][2:]))
    end = [np.bincount(p[N // 10:], minlength=len(pi)) / (N - N // 10) for p in paths]; tv = far(np.mean(end, 0), pi)
    print(f"mark, total variation of 8 chains after the first tenth at most .03: {tv:.4f} {'MET' if tv <= .03 else 'FAILED'}; largest of the single chains {max(far(e, pi) for e in end):.4f}\nZ / Lmax {gap / JUMP:.2e}; " + (f"without knowing Lmax the guarantee per step would be {worst:.1e}" if not any(g[0] for g in s.G) else "with exp output no bound on the evidence is known in advance"))
    json.dump(dict(case=case, steps_exact_bound_pooled_single=rows, tv=tv, gap=gap, worst=worst), open(f"{DIR}/sampler_{case}.json", "w"))
