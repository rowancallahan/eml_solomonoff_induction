"""Bayesian optimization of the prior: four knobs, each a proper prior for every value.  Plan, data, objective, rule: notes/prior_optimization.md (committed before any other point than the present one is evaluated).
t: roots K ~ geometric(q), q ~ Beta(1/t, 1/t): t -> 0 is 2^-(K+1) (now), t = 1 is 1 / ((K+1)(K+2)).   w: prior share of plain inputs among the roots (now W0 = 2^-(LZ+1)); the grammar without them gets 1 - w.
s: every operator price in bits x s, the Kraft sum normalised again (now 1).   c: g = c N in Zellner's prior (now 1).
Cheap value: the saved states of a set ranked again under the new prior, the first one graded.  States the search never visited are missing; the full runs measure that."""
import os, sys, json, pickle, glob; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, model; from math import log, lgamma; from scipy.special import betaln; from scipy.stats import norm, qmc; from scipy.linalg import cho_factor, cho_solve; from scipy.optimize import minimize
LN2 = log(2); lz = lambda s: np.log2(1.25 + sum(2. ** (-s * b) for b in model.BITS.values())); W0 = 2. ** -(lz(1.) + 1); NOW = (0., W0, 1., 1.)
LO, HI = np.array([0., log(W0 / (1 - W0)), log(.7), log(1 / 16)]), np.array([1., log(9.), log(1.4), log(4.)])
knobs = lambda u: (lambda z: (z[0], 1 / (1 + np.exp(-z[1])), np.exp(z[2]), np.exp(z[3])))(LO + np.asarray(u) * (HI - LO)); UNOW = (np.array([0., log(W0 / (1 - W0)), 0., 0.]) - LO) / (HI - LO)  # the unit cube <-> knobs
def size(K, t): K = np.asarray(K, float); return -LN2 * (K + 1) if t < 1e-6 else betaln(1 / t + 1, K + 1 / t) - betaln(1 / t, 1 / t)
def parts(trees):  # of the roots that are no plain inputs: symbols, sum of operator bits, the rest of the price (inputs, pointers, constants) without log2 p; number of inputs in them
    seen, a = set(), np.zeros(4)
    def go(e):
        a[0] += 1
        if e[0] in ("x", "1"): a[2] += 1 if e[0] == "x" else 2; a[3] += e[0] == "x"; return
        if e in seen: a[2] += 1 + np.log2(len(seen)); return
        if not model.nth(e): seen.add(e)
        a[1] += model.BITS[e[0]]; a[2] += 0 if e[0] not in ("sc", "sh") else model.CF if len(e) == 2 else model.CR + model.rat_bits(e[2]); [go(c) for c in model.kids(e)]
    [go(e) for e in trees if e[0] != "x"]; return a
class Set:  # one data set with its scored states
    def __init__(q, z, N, p, c0):
        S = z["states"]; q.S, q.N, q.p = S, N, p; q.K = np.array([len(s[1]) for s in S]); q.nx = np.array([sum(e[0] == "x" for e in s[1]) for s in S]); A = np.array([parts(s[1]) for s in S]); q.n, q.ops, q.rest = A[:, 0], A[:, 1], A[:, 2] + A[:, 3] * np.log2(p)
        q.fix = np.array([lgamma(len(s[1]) + 1) - sum(lgamma(s[1].count(e) + 1) for e in set(s[1])) - LN2 * (2 * s[0] + np.log2(1.25)) for s in S]); q.d = q.K + np.array([sum(map(model.nth, s[1])) for s in S]); q.lev = np.array([s[2] for s in S]); assert z["noise"] != "poisson"
        q.r = np.expm1((c0 + (N - 1 - q.d) / 2 * np.log1p(N) - q.lev) * 2 / (N - 1)) / N; q.c0 = c0; assert (q.r > 0).all()  # rss / total, back from the evidence
        assert np.allclose(q.lp(NOW), [s[2] + s[3] for s in S], rtol=0, atol=1e-6)
    def lp(q, k):
        t, w, s, c = k; g = c * q.N; L = lz(s); m = q.K - q.nx
        return q.c0 + (q.N - 1 - q.d) / 2 * np.log1p(g) - (q.N - 1) / 2 * np.log1p(g * q.r) + q.fix + size(q.K, t) + q.nx * log(w / q.p) + m * log((1 - w) / (1 - 2. ** -(L + 1))) - LN2 * (L * q.n + s * q.ops + q.rest)
    def best(q, k): return int(np.argmax(q.lp(k)))
class GP:  # Matern 5/2 per knob, known noise variance, zero mean; length scales and height by marginal likelihood with weak priors
    def __init__(g, U, y, v):
        g.U, g.y, g.v = np.asarray(U), np.asarray(y), np.asarray(v); f = lambda h: (lambda L: g.y @ cho_solve(L, g.y) / 2 + np.log(np.diag(L[0])).sum() + ((h[:-1] - log(.5)) ** 2).sum() / 2 + (h[-1] - log(3.)) ** 2 / 2)(cho_factor(g.k(g.U, g.U, h) + np.diag(g.v + 1e-6)))
        g.h = min((minimize(f, np.r_[np.full(g.U.shape[1], log(a)), log(3.)], method="L-BFGS-B", bounds=[(-3, 3)] * g.U.shape[1] + [(-3, 4)]) for a in (.3, 1.)), key=lambda r: r.fun).x; g.C = cho_factor(g.k(g.U, g.U, g.h) + np.diag(g.v + 1e-6))
    def k(g, A, B, h): r = np.sqrt((((A[:, None] - B[None]) / np.exp(h[:-1])) ** 2).sum(-1) * 5); return np.exp(2 * h[-1]) * (1 + r + r * r / 3) * np.exp(-r)
    def __call__(g, Z): K = g.k(np.asarray(Z), g.U, g.h); return K @ cho_solve(g.C, g.y), np.sqrt(np.maximum(np.exp(2 * g.h[-1]) - (K * cho_solve(g.C, K.T).T).sum(1), 1e-12))
def expected_gain(m, sd, best): z = (m - best) / sd; return (m - best) * norm.cdf(z) + sd * norm.pdf(z)
points = lambda n: qmc.Sobol(4, seed=0).random(n)  # of the unit cube; n a power of 2
if __name__ == "__main__":  # checks: every prior sums to at most 1, the present point gives the stored scores, the surrogate finds a known maximum
    K = np.arange(400_000); [print(f"t {t}: sum of P(K) = {np.exp(size(K, t)).sum():.5f}") for t in (0., .1, .5, 1.)]; assert np.allclose(size(K[:50], 1.), -np.log((K[:50] + 1.) * (K[:50] + 2))) and np.allclose(size(K[:20], 1e-5), size(K[:20], 0.), atol=1e-2)
    for s in (.7, 1., 1.4): assert abs((1.25 + sum(2. ** (-s * b) for b in model.BITS.values())) / 2 ** lz(s) - 1) < 1e-12
    print("now: share of plain inputs W0 = %.3f; unit cube %s" % (W0, UNOW.round(3)))
    rng = np.random.default_rng(0); U = points(64); f = lambda u: 4 - 20 * ((u - .4) ** 2).sum(1); G = GP(U, f(U) + rng.standard_normal(64), np.ones(64)); Z = points(4096); print("surrogate: known maximum at .4, found at", Z[np.argmax(G(Z)[0])].round(2))
    import time, family as F, infer
    for d in sys.argv[1:]:
        t0 = time.time(); Q = []
        for f in sorted(glob.glob(d + "/*.pkl")): z = pickle.load(open(f, "rb")); D = F.draw(z["seed"]); m = infer.Model(D["X"], D["y"], z["noise"]); Q.append(Set(z, m.N, m.p, m.c0))
        t1 = time.time(); j = [q.best(NOW) for q in Q]; assert not any(j); print(d, len(Q), "sets: stored scores reproduced; loading %.1f s, one point %.3f s" % (t1 - t0, time.time() - t1))
