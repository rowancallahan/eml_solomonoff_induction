"""Learned discrete q over EML trees vs sampling, at equal budgets of exactly-scored trees (D >= 5).
Every method proposes HARD trees (raw bits g, t; canonicalized), scored exactly as eml_svi.posterior:
profiled Gaussian log evidence + 2^-bits prior. Answer = best-scored tree among all trees scored so far.
q (methods C, D) = position-wise Bernoulli over the canonical tree: a bit only counts when its slot is
live (g) / live and unexpanded (t), so q(child | parent live) is a tree-structured branching process.
  prior : stick-breaking prior samples       broad: eml_svi's init guide (loc ~ U(-2,2), scale 2)
  svi   : eml_svi.fit + posterior (relaxed)  cem  : adaptive IS, forward KL(p||q) (tempered if ess>0)
  reinforce: score-function VI on hard gates, reverse KL, leave-one-out baseline, Adam
usage: python vi_discrete.py D method [target ...] [kw=value ...] > results/d5_<method>_D<D>.jsonl"""
import sys, json, time, functools, numpy as np, jax, jax.numpy as jnp
import eml_svi as E, bench as B
from baselines import data

BUDGETS = (1000, 10000, 100000)
sizes = lambda D: [2 ** (d + 1) for d in range(D - 1)] + [2 ** (d + 1) for d in range(D)]

def canon(bits, D):  # bits (M, nbits) 0/1 -> canonical bits (dead bits zeroed, = eml_svi.canonical), live mask
    p = jnp.split(bits, np.cumsum(sizes(D))[:-1], axis=1); g, t = p[:D - 1], p[D - 1:]
    live = [jnp.ones_like(t[0])]
    for d in range(D - 1): live.append(jnp.repeat(live[d] * g[d], 2, axis=1))
    ge = [g[d] * live[d] for d in range(D - 1)]
    tl = [live[d] * (1 - ge[d]) if d < D - 1 else live[d] for d in range(D)]
    return jnp.concatenate(ge + [t[d] * tl[d] for d in range(D)], 1), jnp.concatenate(live[:D - 1] + tl, 1)

@functools.lru_cache
def scorer(D):
    def score(bits, x, y):  # -> log lik (profiled, as eml_svi.posterior), log prior 2^-live bits
        c, mask = canon(bits, D); p = jnp.split(c, np.cumsum(sizes(D))[:-1], axis=1)
        f = jax.vmap(E.tree, (0, 0, None))(p[:D - 1] + [None], p[D - 1:], x + 0j)
        fr, fi, yc = f.real - f.real.mean(1, keepdims=True), f.imag, y - y.mean()
        b = (fr * yc).sum(1) / jnp.maximum((fr ** 2 + fi ** 2).sum(1), 1e-300)
        rss = ((yc - b[:, None] * fr) ** 2).sum(1) + b ** 2 * (fi ** 2).sum(1)
        N = len(y); ll = -N / 2 * jnp.log(rss / N + 1e-300)
        ll = jnp.where(jnp.isfinite(ll), ll, -N / 2 * jnp.log((yc ** 2).sum() / N))  # NaN tree = constant
        return ll, -mask.sum(1) * np.log(2)
    return jax.jit(score), jax.jit(lambda bits: canon(bits, D))

def to_key(row, D):
    return tuple(tuple(int(v) for v in a) for a in np.split(row, np.cumsum(sizes(D))[:-1]))

def from_key(key, D):  # embed a key of depth <= D at depth D
    Dk = len(key) // 2 + 1; g, t = list(key[:Dk - 1]), list(key[Dk - 1:])
    g += [(0,) * 2 ** (d + 1) for d in range(Dk - 1, D - 1)]; t += [(0,) * 2 ** (d + 1) for d in range(Dk, D)]
    return np.concatenate([np.asarray(a, float) for a in g + t])

def target_key(name):  # the EML key a bench.tree_target closes over
    c = B.TARGETS[name][0].__closure__
    assert c is not None and isinstance(c[0].cell_contents, tuple), name
    return c[0].cell_contents

def lq_of(bits, mask, p):
    return (mask * (bits * np.log(p) + (1 - bits) * np.log1p(-p))).sum(1)

def ess_beta(ll, lp_lq, beta0, frac):  # largest beta in [beta0, 1] with ESS >= frac * M (bisection)
    ess = lambda b: (lambda w: w.sum() ** 2 / (w ** 2).sum())(np.exp(b * ll + lp_lq - (b * ll + lp_lq).max()))
    if ess(1.0) >= frac * len(ll): return 1.0
    lo, hi = beta0, 1.0
    for _ in range(40): lo, hi = ((lo + hi) / 2, hi) if ess((lo + hi) / 2) >= frac * len(ll) else (lo, (lo + hi) / 2)
    return lo

def search(method, x, y, D, seed, M=250, max_unique=BUDGETS[-1], max_draws=None, alpha=0.1, eps=0.1,
           ess=0.3, lr=0.02):
    """Runs one proposal method; returns history [(draws, unique, best score, best canonical bits)]."""
    max_draws = max_draws or 20 * max_unique
    rng, (score, cfn), nb = np.random.default_rng(seed + 100), scorer(D), sum(sizes(D))
    xj, yj = jnp.asarray(x), jnp.asarray(y)
    p0 = np.full(nb, 0.5); p, theta, m, v, beta = p0.copy(), np.zeros(nb), np.zeros(nb), np.zeros(nb), 0.0
    seen, best, hist, draws, it = {}, (-np.inf, None), [], 0, 0
    while len(seen) < max_unique and draws < max_draws:
        it += 1
        if method == "prior":
            pi = np.cumprod(rng.beta(1.0, 1.0, (M, D - 1)), 1)
            pr = np.concatenate([np.repeat(pi[:, d:d + 1], 2 ** (d + 1), 1) for d in range(D - 1)]
                                + [np.full((M, nb - 2 ** D + 2), .5)], 1)
        elif method == "broad":  # one fresh guide per 50 draws, P(gate) = Phi(loc / 2)
            loc = np.repeat(rng.uniform(-2, 2, (M // 50, nb)), 50, 0)
            pr = 0.5 * (1 + jax.scipy.special.erf(loc / 2 / np.sqrt(2)))
        elif method == "reinforce": pr = np.broadcast_to(1 / (1 + np.exp(-theta)), (M, nb))
        else:  # cem: mixture (1 - eps) q + eps q0, defensive
            pr = np.where(rng.random((M, 1)) < eps, p0, p)
        bits = (rng.random((M, nb)) < np.asarray(pr)).astype(float)
        can, mask = map(np.asarray, cfn(jnp.asarray(bits)))
        keys = [r.tobytes() for r in np.packbits(can.astype(np.uint8), axis=1)]
        new = {k: i for i, k in enumerate(keys) if k not in seen}  # score each canonical tree once (cache)
        if new:
            idx = list(new.values()); idx += idx[:1] * (2 ** int(np.ceil(np.log2(len(idx)))) - len(idx))  # jit shapes
            seen.update(zip(new, zip(*map(np.asarray, score(jnp.asarray(can[idx]), xj, yj)))))
        ll, lp = np.array([seen[k] for k in keys]).T
        s, draws = ll + lp, draws + M
        i = int(np.argmax(s))
        if s[i] > best[0]: best = (float(s[i]), can[i].copy())
        hist.append((draws, len(seen), best[0], best[1]))
        if method == "cem":
            lq = np.logaddexp(np.log1p(-eps) + lq_of(bits, mask, p), np.log(eps) + lq_of(bits, mask, p0))
            beta = ess_beta(ll, lp - lq, beta, ess) if ess > 0 else 1.0
            lw = beta * ll + lp - lq; w = np.exp(lw - lw.max()); w /= w.sum()
            den = w @ mask; phat = np.where(den > 1e-12, (w @ (mask * bits)) / np.maximum(den, 1e-300), p)
            p = np.clip((1 - alpha) * p + alpha * phat, 1e-3, 1 - 1e-3)
        elif method == "reinforce":
            q = 1 / (1 + np.exp(-theta)); f = s - lq_of(bits, mask, q)
            A = f - (f.sum() - f) / (M - 1)
            g = (A[:, None] * mask * (bits - q)).mean(0)  # ascent direction of the discrete ELBO
            m, v = .9 * m + .1 * g, .999 * v + .001 * g ** 2
            theta += lr * (m / (1 - .9 ** it)) / (np.sqrt(v / (1 - .999 ** it)) + 1e-8)
    return hist

def svi_search(x, y, D, seed, restarts):
    params, _ = E.fit(jnp.asarray(x), jnp.asarray(y), D, seed=seed, restarts=restarts)
    post = E.posterior(params, x, y, D)
    k = from_key(post[0][0], D)
    ll, lp = map(np.asarray, scorer(D)[0](jnp.asarray(k[None]), jnp.asarray(x), jnp.asarray(y)))
    return [(restarts * 2000, len(post), float(ll[0] + lp[0]), k)]

def evaluate(method, name, D, seed, **kw):
    x, y = data(name, seed); f = B.TARGETS[name][0]; t0 = time.time(); kw0 = dict(kw)
    hist = svi_search(x, y, D, seed, kw.pop("restarts")) if method == "svi" else search(method, x, y, D, seed, **kw)
    tk = from_key(target_key(name), D)
    ll, lp = map(np.asarray, scorer(D)[0](jnp.asarray(tk[None]), jnp.asarray(x), jnp.asarray(y)))
    out = dict(method=method, target=name, D=D, seed=seed, kw=kw0, secs=round(time.time() - t0, 1),
               draws=hist[-1][0], unique=hist[-1][1], true_score=float(ll[0] + lp[0]), curve=[])
    rec = functools.lru_cache(lambda b: B.recovered(to_key(np.frombuffer(b), D), D, f))
    buds = [b for b in BUDGETS + (10 ** 6,) if b <= kw.get("max_unique", BUDGETS[-1])]
    for Bud in (buds if method != "svi" else (hist[-1][1],)):
        h = [r for r in hist if r[1] <= Bud * 1.0001] or hist[:1]
        _, u, s, k = h[-1]
        out["curve"].append(dict(budget=Bud, unique=u, best_score=s, found_ge_true=s >= out["true_score"] - 1e-6,
                                 recovered=rec(np.asarray(k, float).tobytes())))
    return out

if __name__ == "__main__":
    D, method = int(sys.argv[1]), sys.argv[2]
    kw = {a.split("=")[0]: json.loads(a.split("=")[1]) for a in sys.argv[3:] if "=" in a}
    names = [a for a in sys.argv[3:] if "=" not in a] or [n for n in B.TARGETS if n[0] == "T"]
    for seed in range(3):
        for nm in names:
            for r in ([dict(kw, restarts=R) for R in (1, 8, 64)] if method == "svi" else [kw]):
                print(json.dumps(evaluate(method, nm, D, seed, **dict(r))), flush=True)
