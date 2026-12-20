"""Baselines for Bayesian EML regression, same tree space / data / recovery test as eml_svi + bench.
enum : exact posterior over ALL canonical trees of depth <= D (closed-form a,b; BIC; exact tree prior).
paper: JAX port of the v16 trainer of arXiv 2603.21852 (softmax leaves, sigmoid gates, tau 2.5 -> 0.01).
usage: python baselines.py enum 2 3 4 | python baselines.py paper 2 3 4 [strict] [vp]"""
import sys, json, time
import numpy as np, jax, jax.numpy as jnp
from scipy.special import logsumexp
import eml_svi as E, bench as B

def data(name, seed):  # identical to bench.run
    f = B.TARGETS[name][0]; rng = np.random.default_rng(seed); x = rng.uniform(B.LO, B.HI, B.N); fx = f(x)
    return x, 1.0 + 2.0 * (fx - fx.mean()) / fx.std() + rng.normal(0, B.NOISE, B.N)

def np_eml(l, r):
    with np.errstate(all="ignore"):
        return np.exp(np.clip(l.real, -E.CLIP, E.CLIP) + 1j * l.imag) - np.log(r)

def slots(x, D):
    """Per budget k: slot options [1, x, nodes_{k-1}...] with values, expanded flag, g-counts per level, #terminals."""
    S = []; vals, n1, n0, nt = None, np.zeros((0, 0), int), np.zeros((0, 0), int), np.zeros(0, int)
    for k in range(1, D + 1):
        V = np.concatenate([np.ones((1, len(x))) + 0j, x[None] + 0j] + ([vals] if k > 1 else []))
        ex = np.r_[0, 0, np.ones(len(nt), int)]
        pad = lambda a: np.concatenate([np.zeros((2, a.shape[1]), int), a])
        g = int(k >= 2)  # slots of a budget-k node have a g gate iff they are above the bottom level
        s1 = np.concatenate([g * ex[:, None], pad(n1)], 1)[:, :k - 1]
        s0 = np.concatenate([g * (1 - ex[:, None]), pad(n0)], 1)[:, :k - 1]
        st = (1 - ex) + np.r_[0, 0, nt]
        S.append((V, s1, s0, st))
        if k < D:  # materialize all nodes of budget k
            vals = np_eml(V[:, None], V[None]).reshape(-1, len(x))
            n1, n0 = [(a[:, None] + a[None]).reshape(len(a) ** 2, k - 1) for a in (s1, s0)]
            nt = (st[:, None] + st[None]).ravel()
    return S

def log_prior(n1, n0, nt, D, q=12):
    """log P(tree) = log E_v[prod_d pi_d^n1_d (1-pi_d)^n0_d] - nt log 2, v_l ~ Beta(1,1) integrated out
    exactly by Gauss-Legendre (integrand is a polynomial of degree <= 2^D)."""
    z, w = np.polynomial.legendre.leggauss(q); z, w = (z + 1) / 2, w / 2
    V = np.stack(np.meshgrid(*[z] * (D - 1), indexing="ij"), -1).reshape(-1, D - 1)
    W = np.prod(np.stack(np.meshgrid(*[w] * (D - 1), indexing="ij"), -1).reshape(-1, D - 1), 1)
    pi = np.cumprod(V, 1)
    rows, inv = np.unique(np.concatenate([n1, n0], 1), axis=0, return_inverse=True)
    lp = logsumexp((rows[:, None, :D - 1] * np.log(pi) + rows[:, None, D - 1:] * np.log1p(-pi)).sum(-1), axis=1, b=W)
    return lp[inv.ravel()] - nt * np.log(2)

def decode(idx, k, sizes, D):
    """Index of a budget-k root node -> canonical key in eml_svi's format."""
    G = [[0] * 2 ** (d + 1) for d in range(D - 1)]; T = [[0] * 2 ** (d + 1) for d in range(D)]
    def put(idx, k, d, i):
        for kk, o in zip((2 * i, 2 * i + 1), divmod(idx, sizes[k - 1])):
            if o >= 2: G[d][kk] = 1; put(o - 2, k - 1, d + 1, kk)
            else: T[d][kk] = o
    put(idx, k, 0, 0); return tuple(map(tuple, G)) + tuple(map(tuple, T))

def enumerate_posterior(x, Y, D, chunk=2e7):
    """Log posterior (BIC) of every canonical depth<=D tree for each column of Y. Likelihood as in eml_svi:
    y ~ N(a + b Re f, s), 0 ~ N(b Im f, s) -> 2N obs; a, b by least squares, s profiled; k = #params."""
    S = slots(x, D); V, s1, s0, st = S[-1]; n = len(V); N = len(x)
    lp = log_prior((s1[:, None] + s1[None]).reshape(-1, D - 1), (s0[:, None] + s0[None]).reshape(-1, D - 1),
                   (st[:, None] + st[None]).ravel(), D)
    Yc = Y - Y.mean(0); Syy = (Yc ** 2).sum(0); out = np.empty((n * n, Y.shape[1]))
    bs = max(1, int(chunk // (n * N)))
    for i in range(0, n, bs):
        F = np_eml(V[i:i + bs, None], V[None]).reshape(-1, N)
        with np.errstate(all="ignore"):
            ok = np.isfinite(F).all(1); m, s = F.real.mean(1, keepdims=True), F.real.std(1, keepdims=True)
            const = s[:, 0] <= 1e-10 * np.maximum(1, np.abs(m[:, 0]))
            fr, fi = np.nan_to_num((F.real - m) / s), np.nan_to_num(F.imag / s)
        rss = Syy - (fr @ Yc) ** 2 / (N + (fi ** 2).sum(1))[:, None]
        rss[const] = Syy; kpar = np.where(const, 2, 3)[:, None]
        ll = -N * np.log(np.maximum(rss, 1e-300) / (2 * N)) - kpar / 2 * np.log(2 * N)
        out[i * n:(i + bs) * n] = np.where(ok[:, None], ll, -np.inf)
    sizes = [len(Sk[0]) for Sk in S]
    return out + lp[:, None], lp, sizes

def run_enum(D, seed, top=50):
    names = list(B.TARGETS); x = data(names[0], seed)[0]
    Y = np.stack([data(nm, seed)[1] for nm in names], 1); t = time.time()
    lpost, lp, sizes = enumerate_posterior(x, Y, D); secs = time.time() - t
    assert abs(logsumexp(lp)) < 1e-8, "tree prior must sum to 1 over canonical trees"
    for j, nm in enumerate(names):
        f = B.TARGETS[nm][0]; post = lpost[:, j] - logsumexp(lpost[:, j])
        best = np.argsort(-post)[:top]; keys = [decode(i, D, sizes, D) for i in best]
        rec = [B.recovered(k, D, f) for k in keys]
        yield dict(target=nm, D=D, dmin=B.TARGETS[nm][1], seed=seed, n_trees=len(post), secs_all_targets=round(secs, 1),
                   map_expr=str(E.to_sympy(keys[0], D)), map_mass=float(np.exp(post[best[0]])), map_recovered=rec[0],
                   first_recovered_rank=rec.index(True) if any(rec) else None,
                   recovered_mass_top50=float(np.exp(post[best][rec]).sum()))

# ---------------- paper (v16) baseline ----------------
def soft_tree(p, x, D, tau, strict):
    """Every slot: terminal = softmax(L/tau) over {1, x}; above the bottom: s = sigmoid(G/tau) picks
    terminal (s->1) vs child. strict=True is v16 proper: x only at the bottom, internal terminal = 1."""
    o, L, G = 0, [], []
    for d in range(D): n = 2 ** (d + 1); L.append(p[o:o + 2 * n].reshape(n, 2)); o += 2 * n
    for d in range(D - 1): n = 2 ** (d + 1); G.append(p[o:o + n]); o += n
    child, inter, probs, gates = None, [], [], []
    for d in reversed(range(D)):
        pr = jax.nn.softmax(L[d] / tau, -1); term = pr[:, :1] + pr[:, 1:] * x
        if child is not None:
            if strict: term = jnp.ones_like(term)
            else: probs.append(pr)
            s = jax.nn.sigmoid(G[d] / tau)[:, None]; gates.append(s.ravel())
            term = jax.lax.complex(s * term.real + (1 - s) * child.real, (1 - s) * child.imag + s * term.imag)
        else: probs.append(pr)
        v = jnp.exp(term[0::2]) - jnp.log(term[1::2])
        child = jax.lax.complex(*[jnp.clip(jnp.nan_to_num(c, nan=0.0, posinf=1e300, neginf=-1e300), -1e300, 1e300)
                                  for c in (v.real, v.imag)]); inter.append(child)
    return child[0], inter, jnp.concatenate(probs), jnp.concatenate(gates) if gates else jnp.zeros(1)

def ls_mse(f, y):
    """min_{a,b} mean |y - a - b f|^2 (imag part penalized) in closed form: variable projection."""
    c = f.real - f.real.mean(); fi = f.imag; sc = jnp.abs(c).max() + jnp.abs(fi).max() + 1e-300
    c, fi, yc = c / sc, fi / sc, y - y.mean()
    return ((yc ** 2).sum() - (c @ yc) ** 2 / ((c ** 2).sum() + (fi ** 2).sum() + 1e-300)) / len(y)

def paper_fit(x, y, D, seed, R=16, S=6000, H=2000, strict=False, vp=False):
    """vp=False: a, b are 2 extra params trained jointly by Adam (init 0, 1); vp=True: LS-profiled every step."""
    rng = np.random.default_rng(seed); nl = sum(2 ** (d + 2) for d in range(D)); ng = sum(2 ** (d + 1) for d in range(D - 1))
    L = rng.normal(size=(R, nl // 2, 2)); Gt = rng.normal(size=(R, ng)) + 4.0   # v16 inits, cycled over restarts
    strat = np.arange(R) % 4; L[strat == 0, :, 0] += 2; L[strat == 2, :, 1] += 1   # biased / uniform / x_biased
    hot = rng.integers(0, 2, L.shape[:2]); L[strat == 3] += 3 * np.eye(2)[hot[strat == 3]]  # random_hot
    Gt[strat == 3] -= 1 + 6 * (rng.random(Gt[strat == 3].shape) < 0.25)
    P0 = jnp.asarray(np.concatenate([L.reshape(R, -1), Gt, np.tile([0., 1.], (R, 1))], 1)); xc = jnp.asarray(x) + 0j; y = jnp.asarray(y)
    def loss(p, tau, lam):
        f, inter, pr, s = soft_tree(p, xc, D, tau, strict); a, b = p[-2], p[-1]
        mse = ls_mse(f, y) if vp else jnp.mean((y - a - b * f.real) ** 2 + (b * f.imag) ** 2)
        inter_pen = jnp.mean(jnp.stack([jnp.mean(jax.nn.relu(jnp.abs(v) - 50) ** 2) for v in inter]))
        ent = jnp.mean(-(pr * jnp.log(pr + 1e-12)).sum(1) * jnp.clip((1 - pr.max(1)) / 0.5, 0, 1))
        bin_ = jnp.mean(s * (1 - s) * (1 - jnp.abs(2 * s - 1)))
        return mse + 1e-4 * inter_pen + lam * (ent + bin_), mse
    def step(c, sch):  # Adam, grad-norm clip 1, skip non-finite steps (as v16)
        p, m, v, k, bp, bl = c; tau, lr, lam = sch
        (l, mse), g = jax.value_and_grad(loss, has_aux=True)(p, tau, lam)
        gn = jnp.linalg.norm(g); good = jnp.isfinite(gn) & jnp.isfinite(l); g = jnp.where(good, g * jnp.minimum(1, 1 / gn), 0)
        k2 = k + good; m2, v2 = .9 * m + .1 * g, .999 * v + .001 * g ** 2
        p2 = p - lr * (m2 / (1 - .9 ** k2)) / (jnp.sqrt(v2 / (1 - .999 ** k2)) + 1e-8)
        p, m, v, k = [jnp.where(good, a, b) for a, b in ((p2, p), (m2, m), (v2, v), (k2, k))]
        better = good & (mse < bl); return (p, m, v, k, jnp.where(better, p, bp), jnp.where(better, mse, bl)), None
    t = np.arange(H) / H; harden = (2.5 * (0.01 / 2.5) ** (t ** 2), 0.01 * np.maximum(0.01, (1 - t) ** 2), 0.02 * t)
    def run(p):
        z = jnp.zeros_like(p); c, _ = jax.lax.scan(step, (p, z, z, 0., p, jnp.inf), (jnp.full(S, 2.5), jnp.full(S, .01), jnp.zeros(S)))
        c, _ = jax.lax.scan(step, (c[4], z, z, 0., c[4], jnp.inf), tuple(map(jnp.asarray, harden)))
        return c[0]
    P = np.asarray(jax.jit(jax.vmap(run))(P0)); keys = []
    for p in P:  # snap: argmax leaf, gate >= 0 -> terminal
        o, ts, gs = 0, [], []
        for d in range(D): n = 2 ** (d + 1); ts.append(p[o:o + 2 * n].reshape(n, 2).argmax(1) * (1 if not strict or d == D - 1 else 0)); o += 2 * n
        for d in range(D - 1): n = 2 ** (d + 1); gs.append(p[o:o + n] < 0); o += n
        keys.append(E.canonical(gs + [None], ts, D))
    mses = [float(ls_mse(E.key_tree(k, D, x), y)) for k in keys]
    return keys, np.nan_to_num(mses, nan=np.inf)

def run_paper(name, D, seed, strict=False, vp=False):
    x, y = data(name, seed); f = B.TARGETS[name][0]; t = time.time()
    keys, mses = paper_fit(x, y, D, seed, strict=strict, vp=vp); b = int(np.argmin(mses))
    return dict(target=name, D=D, seed=seed, strict=strict, vp=vp, secs=round(time.time() - t, 1), snap_mse=float(mses[b]),
                recovered=B.recovered(keys[b], D, f), any_restart_recovered=any(B.recovered(k, D, f) for k in keys),
                expr=str(E.to_sympy(keys[b], D)))

if __name__ == "__main__":
    mode, Ds = sys.argv[1], [int(a) for a in sys.argv[2:] if a.isdigit()]
    for D in Ds:
        for seed in range(3):
            if mode == "enum":
                for r in run_enum(D, seed):
                    if r["dmin"] <= D: print(json.dumps(r), flush=True)
            else:
                for nm, (_, dmin) in B.TARGETS.items():
                    if dmin <= D: print(json.dumps(run_paper(nm, D, seed, "strict" in sys.argv, "vp" in sys.argv)), flush=True)
