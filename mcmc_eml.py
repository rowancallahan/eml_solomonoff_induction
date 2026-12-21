"""Reversible-jump MCMC over sums of EML trees: unbounded depth and width, only finite trees ever instantiated.
  y = linkinv(a + sum_{T in S} b_T T(x)) + N(0, s^2),   link in {id, log}
Tree := leaf | (left, right) = eml(left, right) = exp(left) - ln(right).  Leaf := j (0 -> 1, j -> x_j) |
  ('m', ((j, c), ...)) = prod_j x_j^c_j  (weighted exp unit, as in wide_eml; c in EXPS).
Prior (no caps):
  depth: P(expand a node at depth d) = V^(d+1)  (stick-breaking with every v_l fixed at V: geometric decay)
  leaf:  1 or x_j w.p. (1 - MU) uniformly; unit w.p. MU: s ~ 2^-s on 1..p vars, uniform subset, c_j ~ U(EXPS)
  width: Poisson process (IBP with one row): P(S) ~ RHO^|S| prod_T p(T), terms distinct
Likelihood: a, b, s^2 integrated out under Zellner's g-prior (g = N): log m(y|S) = (N-1-k)/2 log(1+g)
  - (N-1)/2 log(1 + g (1 - R^2)). Exact for the identity link; for the log link R^2 comes from the Gauss-Newton fit.
Moves: birth/death (RJ: no dimension matching since a, b are integrated), regenerate a subtree from the prior,
  grow/prune, leaf swap, link flip. Optional data-driven birth: q(T|S) = (1 - EPS) p(T) + EPS q_pool(T|S), q_pool
  a softmax over a fixed pool of trees by residual correlation (or fixed weights, e.g. SVI inclusion probs).
Parallel tempering over a beta ladder (likelihood tempered, prior not)."""
import time, numpy as np
from math import comb
import wide_eml as W
from scipy.optimize import least_squares

V, MU, RHO, EPS, CAP = 0.6, 0.3, 1.0, 0.5, 30  # CAP: numerical safety cap on depth and width; asserted never to bind
leafy = lambda t: isinstance(t, int) or t[0] == 'm'

def leaf_lp(l, p):
    if isinstance(l, int): return np.log1p(-MU) - np.log(p + 1)
    s = len(l[1]); return np.log(MU) - s * np.log(2) - np.log(1 - .5 ** p) - np.log(comb(p, s)) - s * np.log(len(W.EXPS))

def tree_lp(t, p, d=0):
    pe = V ** (d + 1)
    return np.log1p(-pe) + leaf_lp(t, p) if leafy(t) else np.log(pe) + tree_lp(t[0], p, d + 1) + tree_lp(t[1], p, d + 1)

def draw_leaf(rng, p):
    if rng.random() > MU: return int(rng.integers(p + 1))
    s = 1 + int(rng.choice(p, p=.5 ** np.arange(1, p + 1) / (1 - .5 ** p)))
    return ('m', tuple((int(j), float(c)) for j, c in zip(sorted(rng.choice(p, s, replace=False) + 1), rng.choice(W.EXPS, s))))

def draw_tree(rng, p, d=0):
    assert d < CAP, "depth safety cap bound"
    return (draw_tree(rng, p, d + 1), draw_tree(rng, p, d + 1)) if rng.random() < V ** (d + 1) else draw_leaf(rng, p)

def nodes(t, d=0, path=()):
    yield path, t, d
    if not leafy(t): yield from nodes(t[0], d + 1, path + (0,)); yield from nodes(t[1], d + 1, path + (1,))

def put(t, path, new):
    if not path: return new
    return (put(t[0], path[1:], new), t[1]) if path[0] == 0 else (t[0], put(t[1], path[1:], new))

def fit_mu(M, y, link):
    """Fitted mean for design M = [1, standardized columns]: least squares (id) or Gauss-Newton/LM (log link)."""
    if link == "id" or M.shape[1] == 1: return M @ np.linalg.lstsq(M, y, rcond=None)[0]
    t, w = W.transform(y, "log"); th0 = np.linalg.lstsq(M * np.sqrt(w)[:, None], t * np.sqrt(w), rcond=None)[0]
    return least_squares(lambda th: np.exp(np.clip(M @ th, -700, 700)) - y, th0, method="lm").fun + y

class Problem:
    """Data, caches (column per tree, fit per (set, link)) and an optional proposal pool (trees, Phi, fixed weights)."""
    def __init__(s, X, y, pool=None):
        s.X, s.y, s.N, s.p, s.col, s.fit = X, y, len(y), X.shape[1], {}, {}
        s.tss = np.sum((y - y.mean()) ** 2); s.pool = pool
        if pool:
            s.pidx = {t: i for i, t in enumerate(pool["trees"])}
            s.plp = np.array([tree_lp(t, s.p) for t in pool["trees"]])

    def column(s, t):
        if t not in s.col:
            v = W.ev(t, s.X); ok = np.isfinite(v).all() and np.abs(v).max() < 1e12
            ok = ok and np.abs(v.imag).max() <= 1e-9 * (1 + np.abs(v.real).max()) and v.real.std() > 1e-9 * (1 + np.abs(v.real).mean())
            s.col[t] = v.real if ok else None
        return s.col[t]

    def lml(s, S, link):
        """(log marginal likelihood, fitted mu) of term set S (frozenset) under link."""
        if (S, link) not in s.fit:
            F = [s.column(t) for t in S]; out = (-np.inf, None)
            if all(f is not None for f in F):
                F = np.array(F).T.reshape(s.N, len(S)); M = np.c_[np.ones(s.N), (F - F.mean(0)) / F.std(0)]
                ev = np.linalg.eigvalsh(M.T @ M)  # (squared singular values; SVD of M can fail to converge)
                if ev[0] > 1e-12 * ev[-1]:
                    mu = fit_mu(M, s.y, link)
                    r2, g, k = 1 - np.sum((s.y - mu) ** 2) / s.tss, s.N, len(S)
                    v = (s.N - 1 - k) / 2 * np.log1p(g) - (s.N - 1) / 2 * np.log1p(g * (1 - r2))
                    if np.isfinite(v): out = (v, mu)
            s.fit[S, link] = out
        return s.fit[S, link]

    def log_q_birth(s, t, S, link):
        """log q(T | S): prior draw w.p. 1 - EPS, pool draw w.p. EPS (pool weights: fixed, or softmax of residual fit)."""
        lp = tree_lp(t, s.p)
        if not s.pool: return lp
        w = s.pool_w(S, link); i = s.pidx.get(t)
        return np.logaddexp(np.log1p(-EPS) + lp, np.log(EPS) + np.log(w[i]) if i is not None else -np.inf)

    def pool_w(s, S, link):
        if s.pool.get("wl") is not None: return s.pool["wl"][link]  # fixed weights per link (e.g. SVI q(z = 1))
        mu = s.lml(S, link)[1]; r = s.y - mu
        A = s.pool["Phi"] * (mu[:, None] if link == "log" else 1); A = A - A.mean(0)
        c2 = np.minimum((A.T @ r) ** 2 / ((A ** 2).sum(0) * (r @ r) + 1e-300), 1 - 1e-12)
        g = -s.N / 2 * np.log1p(-c2) * s.pool.get("tau", 0.5); g = np.where(np.isfinite(g), g, -np.inf)
        w = np.exp(g - g.max()); return w / w.sum()

    def draw_birth(s, rng, S, link):
        if not s.pool or rng.random() > EPS: return draw_tree(rng, s.p)
        return s.pool["trees"][rng.choice(len(s.pool["trees"]), p=s.pool_w(S, link))]

def log_post(pr, S, link, beta):
    return beta * pr.lml(S, link)[0] + len(S) * np.log(RHO) + sum(tree_lp(t, pr.p) for t in S)

def step(pr, rng, S, link, beta):
    """One MH move; returns the new (S, link). Every log ratio below is pi'/pi * q(rev)/q(fwd)."""
    u, K, Sl = rng.random(), len(S), list(S)
    if u < .25:  # birth / death
        if rng.random() < .5:
            t = pr.draw_birth(rng, S, link)
            if t in S: return S, link
            S2 = S | {t}; assert len(S2) < CAP, "width safety cap bound"
            la = log_post(pr, S2, link, beta) - log_post(pr, S, link, beta) - np.log(K + 1) - pr.log_q_birth(t, S, link)
        else:
            if K == 0: return S, link
            t = Sl[rng.integers(K)]; S2 = S - {t}
            la = log_post(pr, S2, link, beta) - log_post(pr, S, link, beta) + np.log(K) + pr.log_q_birth(t, S2, link)
        return (S2, link) if np.log(rng.random()) < la else (S, link)
    if u < .3:  # link flip
        l2 = "log" if link == "id" else "id"
        return (S, l2) if np.log(rng.random()) < beta * (pr.lml(S, l2)[0] - pr.lml(S, link)[0]) else (S, link)
    if K == 0: return S, link
    t = Sl[rng.integers(K)]; nd = list(nodes(t)); extra = 0.0
    if u < .6:  # regenerate the subtree at a uniform node from the prior (net ratio: L'/L * n(T)/n(T'))
        path, _, d = nd[rng.integers(len(nd))]; t2 = put(t, path, draw_tree(rng, pr.p, d))
        extra = np.log(len(nd)) - np.log(sum(1 for _ in nodes(t2))) + tree_lp(t, pr.p) - tree_lp(t2, pr.p)
    elif u < .8:  # leaf swap (leaf prior as proposal: ratio = L'/L)
        lv = [(pa, d) for pa, x, d in nd if leafy(x)]; pa, d = lv[rng.integers(len(lv))]; t2 = put(t, pa, draw_leaf(rng, pr.p))
        extra = tree_lp(t, pr.p) - tree_lp(t2, pr.p)
    else:  # grow a leaf into eml(leaf, leaf) / prune eml(leaf, leaf) into a leaf
        lv = [(pa, d) for pa, x, d in nd if leafy(x)]; pp = [(pa, d) for pa, x, d in nd if not leafy(x) and leafy(x[0]) and leafy(x[1])]
        if rng.random() < .5:
            pa, d = lv[rng.integers(len(lv))]; l1, l2 = draw_leaf(rng, pr.p), draw_leaf(rng, pr.p)
            assert d + 1 < CAP, "depth safety cap bound"
            t2 = put(t, pa, (l1, l2)); npp = sum(1 for _, x, _ in nodes(t2) if not leafy(x) and leafy(x[0]) and leafy(x[1]))
            old = dict((q, x) for q, x, _ in nd)[pa]
            extra = np.log(len(lv)) - np.log(npp) - leaf_lp(l1, pr.p) - leaf_lp(l2, pr.p) + leaf_lp(old, pr.p)
        else:
            if not pp: return S, link
            pa, d = pp[rng.integers(len(pp))]; l = draw_leaf(rng, pr.p); t2 = put(t, pa, l); old = dict((q, x) for q, x, _ in nd)[pa]
            nl2 = sum(1 for _, x, _ in nodes(t2) if leafy(x))
            extra = np.log(len(pp)) - np.log(nl2) - leaf_lp(l, pr.p) + leaf_lp(old[0], pr.p) + leaf_lp(old[1], pr.p)
    if t2 == t or t2 in S: return S, link
    S2 = (S - {t}) | {t2}
    la = log_post(pr, S2, link, beta) - log_post(pr, S, link, beta) + extra
    return (S2, link) if np.log(rng.random()) < la else (S, link)

def fkey(mu):  # function identity: fitted values, scale-free, rounded
    return np.round(mu / np.abs(mu).max(), 6).tobytes()

def run_chain(pr, seconds, seed, betas=(1.0, .3, .1), thin=5, init=(frozenset(), "id")):
    """PT ladder; records (time, function key) of the cold chain every `thin` sweeps. Returns trace + representatives."""
    rng, st, t0, trace, rep, n = np.random.default_rng(seed), [init] * len(betas), time.time(), [], {}, 0
    while time.time() - t0 < seconds:
        st = [step(pr, rng, S, l, b) for (S, l), b in zip(st, betas)]
        i = rng.integers(len(betas) - 1) if len(betas) > 1 else None
        if i is not None:
            (Si, li), (Sj, lj) = st[i], st[i + 1]
            if np.log(rng.random()) < (betas[i] - betas[i + 1]) * (pr.lml(Sj, lj)[0] - pr.lml(Si, li)[0]):
                st[i], st[i + 1] = st[i + 1], st[i]
        n += 1
        if n % thin == 0:
            S, l = st[0]; lml, mu = pr.lml(S, l); k = fkey(mu)
            tt = time.time() - t0; rep.setdefault(k, (S, l, lml + log_post(pr, S, l, 0.0), tt)); trace.append((tt, k, (S, l)))
    return dict(trace=trace, rep=rep, sweeps=n)

def posterior(chains, t_max=np.inf, burn=.2, level=1):
    """Visit-frequency posterior (samples with burn*t_max < time <= t_max), pooled over chains.
    level 1: functions (states merged by fitted values); level 2: states (term set, link)."""
    c = {}
    for ch in chains:
        T = min(t_max, ch["trace"][-1][0]) if ch["trace"] else 0
        for e in ch["trace"]:
            if burn * T < e[0] <= T: c[e[level]] = c.get(e[level], 0) + 1
    tot = sum(c.values()); return {k: v / tot for k, v in sorted(c.items(), key=lambda kv: -kv[1])}
